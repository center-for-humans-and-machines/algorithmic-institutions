"""The published works each version's notes cite, resolved to canonical records.

    python references.py --versions versions.jsonl --out-dir <dir>
        [--cache references_cache.json] [--offline]

The citations are read by script, no model: the notes' "## References"
section, one work per line as authors, year, title (or "none"), and for
notes without that section the Rationale's "Reference: ..." lines
(collect.note_references, already in each version's "references"). Each
distinct citation is looked up in OpenAlex, then Crossref, for one
canonical record (id, DOI, authors, year, title, match score) or "not
found". Citations that resolve to the same work (same DOI, else same id) are
merged. Lookups are cached in --cache, so a rerun makes no new request for a
citation seen before. Only the citation string is sent, with a generic
User-Agent and no email address, one request per second at most.

Writes to --out-dir: references.tsv (one row per version and citation:
version id, source, citation, work key, found, match score; source "none"
for notes that cite nothing and "absent" for notes with no references
given), works.json (one entry per work: its record, the citation
variants, the versions citing it), and the citation table, per setting
(experiment) and mode: citations.tsv (every work with the number and share
of the group's versions whose notes list it, most cited first) and
citations.md (the share of versions that name any source, and the
--top works).
"""

import argparse
import csv
from collections import Counter
import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import note_references  # noqa: E402
from rate import read_jsonl  # noqa: E402

USER_AGENT = "citation-lookup/0.1"
MIN_INTERVAL = 1.0  # seconds between requests
MATCH_THRESHOLD = 0.7
#: a rate limit that asks for a longer wait makes the service unavailable for
#: the rest of the run (OpenAlex's daily budget: hours); its lookups go on
#: with the other service, and what they do not find is not cached
MAX_WAIT = 120
UNAVAILABLE = set()


class Unavailable(Exception):
    pass


def normalise(text):
    """Lower case ASCII words, no punctuation, single spaces."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def year_of(citation):
    found = re.search(r"\b(19|20)\d{2}\b", citation)
    return int(found.group(0)) if found else None


def title_guess(citation):
    """The text after the year, the title in "authors, year, title"; the
    whole citation when nothing follows the year."""
    year = re.search(r"\b(19|20)\d{2}\b\)?[.,:;]?", citation)
    rest = citation[year.end() :] if year else ""
    return rest if len(normalise(rest).split()) >= 3 else citation


def match_score(citation, title, surname, year):
    """How well a candidate (its title, first author's surname, year) matches
    a citation: 0.6 title similarity, 0.25 author, 0.15 year."""
    guess = normalise(title_guess(citation))
    cand = normalise(title or "")
    if not cand:
        return 0.0
    words = cand.split()
    recall = sum(w in guess.split() for w in words) / len(words)
    similarity = max(difflib.SequenceMatcher(None, guess, cand).ratio(), recall)
    author = 1.0 if surname and normalise(surname) in normalise(citation) else 0.0
    cited = year_of(citation)
    years = (
        1.0
        if cited == year
        else 0.5 if cited and year and abs(cited - year) == 1 else 0.0
    )
    return round(0.6 * similarity + 0.25 * author + 0.15 * years, 3)


_last = [0.0]


def http_get_json(url):
    """GET a JSON document, at most one request per MIN_INTERVAL, retrying
    rate limits and server errors (Retry-After honoured)."""
    for attempt in range(4):
        wait = _last[0] + MIN_INTERVAL - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            wait = float(e.headers.get("Retry-After") or 5 * (attempt + 1))
            if e.code == 429 and wait > MAX_WAIT:
                raise Unavailable(f"rate limit, retry after {wait:.0f} s") from None
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(wait)
    raise RuntimeError("unreachable")


def openalex(citation):
    query = urllib.parse.urlencode({"search": title_guess(citation), "per-page": 5})
    for work in http_get_json(f"https://api.openalex.org/works?{query}")["results"]:
        authors = [a["author"]["display_name"] for a in work.get("authorships", [])]
        surname = authors[0].split()[-1] if authors else None
        title = work.get("display_name") or work.get("title")
        doi = (work.get("doi") or "").replace("https://doi.org/", "").lower()
        yield {
            "source": "openalex",
            "id": work["id"].rsplit("/", 1)[-1],
            "doi": doi or None,
            "authors": authors,
            "year": work.get("publication_year"),
            "title": title,
            "match_score": match_score(
                citation, title, surname, work.get("publication_year")
            ),
        }


def crossref(citation):
    query = urllib.parse.urlencode({"query.bibliographic": citation, "rows": 5})
    for item in http_get_json(f"https://api.crossref.org/works?{query}")["message"][
        "items"
    ]:
        people = item.get("author") or []
        authors = [
            " ".join(x for x in (p.get("given"), p.get("family")) if x) for p in people
        ]
        title = (item.get("title") or [None])[0]
        parts = (item.get("issued") or {}).get("date-parts") or [[None]]
        year = parts[0][0]
        surname = people[0].get("family") if people else None
        yield {
            "source": "crossref",
            "id": f"doi:{item['DOI'].lower()}",
            "doi": item["DOI"].lower(),
            "authors": authors,
            "year": year,
            "title": title,
            "match_score": match_score(citation, title, surname, year),
        }


def lookup(citation):
    """The best candidate above MATCH_THRESHOLD, OpenAlex first, then
    Crossref; or {"found": False, "best_score": ...}."""
    best, skipped = 0.0, []
    for service in (openalex, crossref):
        if service.__name__ in UNAVAILABLE:
            skipped.append(service.__name__)
            continue
        try:
            candidates = sorted(service(citation), key=lambda c: -c["match_score"])
        except Unavailable as e:
            print(f"{service.__name__} unavailable: {e}", file=sys.stderr)
            UNAVAILABLE.add(service.__name__)
            skipped.append(service.__name__)
            continue
        if candidates and candidates[0]["match_score"] >= MATCH_THRESHOLD:
            return {"found": True, **candidates[0]}
        if candidates:
            best = max(best, candidates[0]["match_score"])
    return {
        "found": False,
        "best_score": best,
        **({"skipped": skipped} if skipped else {}),
    }


def work_key(record, citation):
    if record.get("found"):
        return f"doi:{record['doi']}" if record.get("doi") else record["id"]
    return f"unresolved:{normalise(citation)}"


def same_work(a, b):
    """Whether two found records are one work listed twice (a working paper
    and its article, two databases' records): the same year, and the same
    title, or one title the start of the other with similar first authors."""
    if a.get("year") != b.get("year") or not a.get("year"):
        return False
    ta, tb = normalise(a.get("title") or ""), normalise(b.get("title") or "")
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    short, long = sorted((ta, tb), key=len)
    if len(short.split()) < 3 or not (long + " ").startswith(short + " "):
        return False
    sa, sb = (normalise((r.get("authors") or [""])[0]).split() for r in (a, b))
    return bool(sa and sb) and (
        difflib.SequenceMatcher(None, sa[-1], sb[-1]).ratio() >= 0.8
    )


def canonical_keys(records, counts):
    """{work key: canonical key}: found records of one work (same_work) go
    to one key: a DOI's before another, then the one cited most often."""
    found = {k: r for k, r in records.items() if r.get("found")}
    keys = sorted(found, key=lambda k: (not k.startswith("doi:"), -counts.get(k, 0), k))
    canon = {}
    for k in keys:
        canon[k] = next(
            (
                c
                for c in keys
                if c in canon and canon[c] == c and same_work(found[c], found[k])
            ),
            k,
        )
    return canon


def resolve(citations, cache_path, offline=False):
    """{citation: record}, from the cache or looked up (and cached)."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    out = {}
    for citation in citations:
        key = normalise(citation)
        if key not in cache:
            if offline:
                out[citation] = {"found": False, "best_score": None, "offline": True}
                continue
            record = lookup(citation)
            if record.get("skipped"):  # asked again on a later run
                out[citation] = record
                continue
            cache[key] = record
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
            tmp.replace(cache_path)
        out[citation] = cache[key]
    return out


def version_citations(versions):
    """[(version id, source, [citations])]: source "note", "none" (the notes
    cite nothing) or "absent" (the notes give no references)."""
    out = []
    for v in versions:
        refs = v["references"] if "references" in v else note_references(v["sections"])
        source = "absent" if refs is None else "note" if refs else "none"
        out.append((v["id"], source, refs or []))
    return out


def work_label(work):
    """ "<first author's surname> et al., <year>, <title>" of a found work;
    the first citation variant of an unresolved one."""
    record = work["record"]
    if not record.get("found"):
        return work["variants"][0]
    authors = record.get("authors") or []
    who = authors[0].split()[-1] if authors else "?"
    who += (
        " et al."
        if len(authors) > 2
        else f" and {authors[1].split()[-1]}" if len(authors) == 2 else ""
    )
    return f"{who}, {record.get('year')}, {record.get('title')}"


def citation_table(versions, cited, works):
    """(groups, rows): per (setting, mode), the number of versions and of
    those that name any source; per group and work, the versions whose notes
    list it and their share, most cited first."""
    group_of = {v["id"]: (v.get("setting"), v.get("mode")) for v in versions}
    groups = {}
    for vid, source, _ in cited:
        g = groups.setdefault(group_of[vid], {"versions": 0, "any": 0, "absent": 0})
        g["versions"] += 1
        g["any"] += source == "note"
        g["absent"] += source == "absent"
    rows = []
    for key in sorted(groups, key=str):
        counts = Counter()
        for work in works.values():
            counts[work["work"]] = sum(group_of[v] == key for v in work["cited_by"])
        ranked = sorted((-n, w) for w, n in counts.items() if n)
        for rank, (n, w) in enumerate(ranked, 1):
            rows.append(
                {
                    "setting": key[0],
                    "mode": key[1],
                    "rank": rank,
                    "work": w,
                    "label": work_label(works[w]),
                    "versions": -n,
                    "share": round(-n / groups[key]["versions"], 4),
                }
            )
    return groups, rows


def citations_md(groups, rows, top):
    lines = [
        "# Works the agents cite\n",
        "Share of versions (in one-change chains: changes) whose notes list a"
        " work, per experiment and mode; a version counts once per work.\n",
    ]
    for (setting, mode), g in sorted(groups.items(), key=str):
        n = g["versions"]
        lines.append(f"## {setting}, {mode}\n")
        lines.append(
            f"{n} versions; {g['any']} ({g['any'] / n:.1%}) name any source,"
            f" {g['absent']} give no References section.\n"
        )
        lines.append("| rank | work | versions | share |")
        lines.append("|---|---|---|---|")
        for row in rows:
            if (row["setting"], row["mode"]) == (setting, mode) and row["rank"] <= top:
                lines.append(
                    f"| {row['rank']} | {row['label']} | {row['versions']} |"
                    f" {row['share']:.1%} |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--versions", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache", default=None, help="default <out-dir>/cache")
    parser.add_argument("--offline", action="store_true", help="the cache only")
    parser.add_argument("--top", type=int, default=15, help="works in citations.md")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    versions = read_jsonl(args.versions)
    cited = version_citations(versions)
    distinct = sorted({c for _, _, refs in cited for c in refs})
    records = resolve(
        distinct, args.cache or out / "references_cache.json", args.offline
    )
    keys = {c: work_key(records[c], c) for c in distinct}
    counts = Counter(keys[c] for _, _, refs in cited for c in refs)
    canon = canonical_keys({keys[c]: records[c] for c in distinct}, counts)
    by_key = {keys[c]: records[c] for c in distinct}
    works = {}
    with open(out / "references.tsv", "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", "source", "citation", "work", "found", "match_score"])
        for vid, source, refs in cited:
            if not refs:
                writer.writerow([vid, source, "", "", "", ""])
            for c in refs:
                record = records[c]
                key = canon.get(keys[c], keys[c])
                work = works.setdefault(
                    key,
                    {
                        "work": key,
                        "record": by_key[key],
                        "variants": [],
                        "cited_by": [],
                    },
                )
                if c not in work["variants"]:
                    work["variants"].append(c)
                if vid not in work["cited_by"]:
                    work["cited_by"].append(vid)
                writer.writerow(
                    [vid, source, c, key, record["found"], record.get("match_score")]
                )
    (out / "works.json").write_text(
        json.dumps(list(works.values()), indent=1, ensure_ascii=False)
    )
    groups, rows = citation_table(versions, cited, works)
    with open(out / "citations.tsv", "w", newline="") as f:
        fields = ["setting", "mode", "rank", "work", "label", "versions", "share"]
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (out / "citations.md").write_text(citations_md(groups, rows, args.top))
    found = sum(w["record"]["found"] for w in works.values())
    print(
        f"{len(cited)} versions, {len(distinct)} distinct citations,"
        f" {len(works)} works ({found} found) to {out}"
    )


if __name__ == "__main__":
    main()
