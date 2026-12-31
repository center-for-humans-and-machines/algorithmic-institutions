"""One table of every version's labels, and how far the raters agree.

    python aggregate.py --versions versions.jsonl --ratings r1.jsonl r2.jsonl
        r3.jsonl --out-dir <dir> [--rulebook rulebook.md]

Uses each rater's latest line per item made with this rulebook (its hash);
lines of another rulebook are counted and left out. An invalid answer is a
missing label.

labels.tsv, one row per version: its fields, change_kind and the stated
operation; for its rule and its change, each rater's features (";"-joined)
and the majority set (the features at least two raters name). A change
that is not rated takes its majority by script: a first punishment's change
features are its rule features, a values-only change has "none of these",
a first rule has no change. consistent: for a rated change whose base is
labelled too, whether the features that differ between the base's and the
version's majority rule features are all among the majority change
features (a consistency check, not a verdict).

agreement.md and agreement.json: per feature, separately for rule items and
change items, each pair's agreement, Cohen's kappa and confusion table
(items both answered) and Fleiss' kappa over the three (items all
answered); and the consistency rate.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rate import NONE, RULEBOOK, load_rulebook, read_jsonl  # noqa: E402

FIELDS = (
    "id",
    "run",
    "campaign",
    "mode",
    "setting",
    "chain",
    "version",
    "base_version",
)
FIELDS += ("origin_model", "status", "score", "score_se", "change_kind", "operation")
KINDS = ("rule", "change")


def load_ratings(path, sha):
    """(rater name, {item id: features or None}, lines of other rulebooks)."""
    latest, other, names = {}, 0, set()
    for r in read_jsonl(path):
        if r["rulebook_sha"] != sha:
            other += 1
            continue
        names.add(r["model"])
        latest[r["id"]] = r["labels"]["features"] if r["valid"] else None
    if len(names) > 1:
        raise SystemExit(f"{path}: more than one model {sorted(names)}")
    return (names.pop() if names else Path(path).stem), latest, other


def majority_set(answers, categories, min_votes=2):
    """The categories at least `min_votes` of the answers (lists or None)
    name, in the rulebook's order; None when fewer than min_votes answered."""
    given = [a for a in answers if a is not None]
    if len(given) < min_votes:
        return None
    counts = Counter(c for a in given for c in a)
    return [c for c in categories if counts[c] >= min_votes]


def cohen_kappa(a, b):
    """Cohen's kappa of two equal-length label lists (None when undefined)."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def fleiss_kappa(rows):
    """Fleiss' kappa of rows of equally many labels (None when undefined)."""
    if not rows:
        return None
    m = len(rows[0])
    totals, agreement = Counter(), 0.0
    for row in rows:
        counts = Counter(row)
        totals.update(counts)
        agreement += (sum(c * c for c in counts.values()) - m) / (m * (m - 1))
    p_bar = agreement / len(rows)
    p_e = sum((c / (len(rows) * m)) ** 2 for c in totals.values())
    return None if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def agreement(per_rater):
    """{"pairs": [...], "fleiss": {...}} for one item, from {rater: {id:
    value}}."""
    raters = list(per_rater)
    ids = sorted(set().union(*[set(v) for v in per_rater.values()]))
    pairs = []
    for r1, r2 in combinations(raters, 2):
        both = [
            (per_rater[r1].get(i), per_rater[r2].get(i))
            for i in ids
            if per_rater[r1].get(i) is not None and per_rater[r2].get(i) is not None
        ]
        a, b = [x for x, _ in both], [y for _, y in both]
        pairs.append(
            {
                "raters": [r1, r2],
                "n": len(both),
                "agreement": (
                    sum(x == y for x, y in both) / len(both) if both else None
                ),
                "cohen_kappa": cohen_kappa(a, b),
                "confusion": dict(
                    sorted(Counter(f"{x} | {y}" for x, y in both).items())
                ),
            }
        )
    full = [
        [per_rater[r].get(i) for r in raters]
        for i in ids
        if all(per_rater[r].get(i) is not None for r in raters)
    ]
    fleiss = fleiss_kappa(full) if len(raters) >= 3 else None
    return {"pairs": pairs, "fleiss": {"n": len(full), "kappa": fleiss}}


def overall(per_feature_kind, sets_kind):
    """Over every feature of one item kind: Fleiss' kappa of the pooled
    yes/no decisions (item x feature, all raters answered), the mean of the
    features' Fleiss' kappas, and per pair the share of items with the
    same feature set (exact agreement) and the pooled Cohen's kappa."""
    raters = list(sets_kind)
    pooled = {r: {} for r in raters}
    for f, per_rater in per_feature_kind.items():
        for r in raters:
            for item, value in per_rater[r].items():
                pooled[r][f"{item}|{f}"] = value
    res = agreement(pooled)
    kappas = [
        fleiss_kappa(
            [
                [per_rater[r][i] for r in raters]
                for i in per_rater[raters[0]]
                if all(per_rater[r].get(i) is not None for r in raters)
            ]
        )
        for per_rater in per_feature_kind.values()
    ]
    kappas = [k for k in kappas if k is not None]
    exact = []
    for r1, r2 in combinations(raters, 2):
        both = [
            (sets_kind[r1][i], sets_kind[r2][i])
            for i in sets_kind[r1]
            if sets_kind[r1][i] is not None and sets_kind[r2].get(i) is not None
        ]
        exact.append(
            {
                "raters": [r1, r2],
                "n": len(both),
                "exact": (
                    sum(set(x) == set(y) for x, y in both) / len(both) if both else None
                ),
            }
        )
    items = [i for i in sets_kind[raters[0]]] if raters else []
    all3 = [i for i in items if all(sets_kind[r].get(i) is not None for r in raters)]
    same = sum(len({tuple(sorted(sets_kind[r][i])) for r in raters}) == 1 for i in all3)
    return {
        "pooled_fleiss": res["fleiss"],
        "pooled_pairs": [
            {k: p[k] for k in ("raters", "n", "agreement", "cohen_kappa")}
            for p in res["pairs"]
        ],
        "mean_feature_fleiss": sum(kappas) / len(kappas) if kappas else None,
        "exact_pairs": exact,
        "exact_all": {"n": len(all3), "rate": same / len(all3) if all3 else None},
    }


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def report_md(results, sha):
    lines = [f"# Rater agreement\n\nRulebook sha256 {sha[:12]}.\n"]
    c = results["consistency"]
    lines.append(
        f"Consistency of rated changes: {c['consistent']} of {c['n']}"
        f" ({fmt(c['rate'])}); {c['no_difference']} with no difference in"
        " the majority rule features.\n"
    )
    lines.append("## Overall\n")
    lines.append(
        "| items | pooled Fleiss' kappa (n) | mean of the features' Fleiss' kappas |"
        " same feature set, all raters (n) |"
    )
    lines.append("|---|---|---|---|")
    for kind in KINDS:
        o = results["overall"][kind]
        lines.append(
            f"| {kind} | {fmt(o['pooled_fleiss']['kappa'])} ({o['pooled_fleiss']['n']})"
            f" | {fmt(o['mean_feature_fleiss'])} | {fmt(o['exact_all']['rate'])}"
            f" ({o['exact_all']['n']}) |"
        )
    lines.append("")
    lines.append(
        "| items | raters | agreement (pooled) | Cohen's kappa (pooled) |"
        " same feature set |"
    )
    lines.append("|---|---|---|---|---|")
    for kind in KINDS:
        o = results["overall"][kind]
        for p, e in zip(o["pooled_pairs"], o["exact_pairs"]):
            lines.append(
                f"| {kind} | {p['raters'][0]} / {p['raters'][1]} |"
                f" {fmt(p['agreement'])} | {fmt(p['cohen_kappa'])} |"
                f" {fmt(e['exact'])} |"
            )
    lines.append("")
    lines.append("## Per feature\n")
    lines.append(
        "| items | feature | Fleiss' kappa (n) | pairwise agreement | Cohen's kappa |"
    )
    lines.append("|---|---|---|---|---|")
    for kind in KINDS:
        for feature, res in results[kind].items():
            pairs = res["pairs"]
            lines.append(
                f"| {kind} | {feature} | {fmt(res['fleiss']['kappa'])}"
                f" ({res['fleiss']['n']}) | "
                + " / ".join(fmt(p["agreement"]) for p in pairs)
                + " | "
                + " / ".join(fmt(p["cohen_kappa"]) for p in pairs)
                + " |"
            )
    lines.append("")
    lines.append(
        "Pairs in the order: "
        + ", ".join(
            f"{p['raters'][0]} / {p['raters'][1]}"
            for p in results["overall"]["rule"]["pooled_pairs"]
        )
        + ".\n"
    )
    for kind in KINDS:
        lines.append(f"## {kind.capitalize()} items\n")
        for feature, res in results[kind].items():
            lines.append(f"### {feature}\n")
            fleiss = res["fleiss"]
            lines.append(f"Fleiss' kappa {fmt(fleiss['kappa'])} (n {fleiss['n']})\n")
            lines.append("| raters | n | agreement | Cohen's kappa | confusion |")
            lines.append("|---|---|---|---|---|")
            for p in res["pairs"]:
                conf = ", ".join(f"{k}: {v}" for k, v in p["confusion"].items())
                lines.append(
                    f"| {p['raters'][0]} / {p['raters'][1]} | {p['n']} |"
                    f" {fmt(p['agreement'])} | {fmt(p['cohen_kappa'])} | {conf} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def joined(features):
    return None if features is None else ";".join(features)


def aggregate(versions, ratings_files, rulebook=RULEBOOK):
    """(table rows, results, rulebook sha)."""
    _, sha, dims = load_rulebook(rulebook)
    categories = dims["features"]["categories"]
    raters = {}
    for path in ratings_files:
        name, latest, other = load_ratings(path, sha)
        if other:
            print(
                f"{path}: {other} lines of another rulebook left out", file=sys.stderr
            )
        raters[name] = latest
    rows, majorities = [], {}
    per_feature = {k: {f: {r: {} for r in raters} for f in categories} for k in KINDS}
    sets = {k: {r: {} for r in raters} for k in KINDS}
    for v in versions:
        row = {k: v.get(k) for k in FIELDS}
        for kind in KINDS:
            item = f"{v['id']}#{kind}"
            answers = {r: raters[r].get(item) for r in raters}
            for r, a in answers.items():
                row[f"{kind} [{r}]"] = joined(a)
                if item in raters[r]:
                    sets[kind][r][item] = a
                for f in categories:
                    per_feature[kind][f][r][item] = (
                        None if a is None else ("yes" if f in a else "no")
                    )
            row[f"{kind} [majority]"] = majority_set(answers.values(), categories)
        kind = v.get("change_kind")
        if kind == "first punishment":
            row["change [majority]"] = row["rule [majority]"]
        elif kind == "values only":
            row["change [majority]"] = [NONE]
        elif kind != "rated":
            row["change [majority]"] = None
        majorities[v["id"]] = row["rule [majority]"]
        rows.append(row)
    n = consistent = empty = 0
    for v, row in zip(versions, rows):
        row["consistent"] = None
        base = majorities.get(v.get("base_id"))
        own, change = row["rule [majority]"], row["change [majority]"]
        if v.get("change_kind") != "rated" or None in (base, own, change):
            continue
        differ = (set(base) ^ set(own)) - {NONE}
        row["consistent"] = differ <= set(change)
        n += 1
        consistent += row["consistent"]
        empty += not differ
    for row in rows:
        for kind in KINDS:
            row[f"{kind} [majority]"] = joined(row[f"{kind} [majority]"])
    results = {
        kind: {
            f: agreement(per_feature[kind][f])
            for f in categories
            if any(per_feature[kind][f][r] for r in raters)
        }
        for kind in KINDS
    }
    results["overall"] = {k: overall(per_feature[k], sets[k]) for k in KINDS}
    results["consistency"] = {
        "n": n,
        "consistent": consistent,
        "rate": consistent / n if n else None,
        "no_difference": empty,
    }
    return rows, results, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--versions", required=True)
    parser.add_argument("--ratings", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rulebook", default=str(RULEBOOK))
    args = parser.parse_args()
    rows, results, sha = aggregate(
        read_jsonl(args.versions), args.ratings, args.rulebook
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.tsv", "w", newline="") as f:
        fields = list(rows[0]) if rows else FIELDS
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        # "n/a", not an empty last field: trailing tabs do not survive editors
        # and the repository's whitespace hook
        writer.writerows(
            {**r, "consistent": "n/a" if r["consistent"] is None else r["consistent"]}
            for r in rows
        )
    (out / "agreement.json").write_text(json.dumps(results, indent=1) + "\n")
    (out / "agreement.md").write_text(report_md(results, sha))
    print(f"{len(rows)} versions to {out}; consistency {results['consistency']}")


if __name__ == "__main__":
    main()
