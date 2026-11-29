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

Writes to --out-dir: references.csv (one row per version and citation:
version id, source, citation, work key, found, match score; source "none"
for notes that cite nothing and "absent" for notes with no references
given) and works.json (one entry per work: its record, the citation
variants, the versions citing it).
"""

import argparse
import csv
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
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 5 * (attempt + 1)))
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
    best = 0.0
    for service in (openalex, crossref):
        candidates = sorted(service(citation), key=lambda c: -c["match_score"])
        if candidates and candidates[0]["match_score"] >= MATCH_THRESHOLD:
            return {"found": True, **candidates[0]}
        if candidates:
            best = max(best, candidates[0]["match_score"])
    return {"found": False, "best_score": best}


def work_key(record, citation):
    if record.get("found"):
        return f"doi:{record['doi']}" if record.get("doi") else record["id"]
    return f"unresolved:{normalise(citation)}"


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
            cache[key] = lookup(citation)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--versions", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache", default=None, help="default <out-dir>/cache")
    parser.add_argument("--offline", action="store_true", help="the cache only")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cited = version_citations(read_jsonl(args.versions))
    distinct = sorted({c for _, _, refs in cited for c in refs})
    records = resolve(
        distinct, args.cache or out / "references_cache.json", args.offline
    )
    works = {}
    with open(out / "references.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "source", "citation", "work", "found", "match_score"])
        for vid, source, refs in cited:
            if not refs:
                writer.writerow([vid, source, "", "", "", ""])
            for c in refs:
                record = records[c]
                key = work_key(record, c)
                work = works.setdefault(
                    key, {"work": key, "record": record, "variants": [], "cited_by": []}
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
    found = sum(w["record"]["found"] for w in works.values())
    print(
        f"{len(cited)} versions, {len(distinct)} distinct citations,"
        f" {len(works)} works ({found} found) to {out}"
    )


if __name__ == "__main__":
    main()
