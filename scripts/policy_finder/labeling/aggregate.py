"""One table of every version's labels, and how far the raters agree.

    python aggregate.py --versions versions.jsonl --ratings r1.jsonl r2.jsonl
        r3.jsonl --out-dir <dir> [--rulebook rulebook.md]

Uses each rater's latest line per version made with this rulebook (its hash);
lines of another rulebook are counted and left out. An invalid answer is a
missing label.

labels.csv, one row per version: its fields, and per dimension each rater's
label and the majority (the label at least two raters give; empty when all
differ or fewer than two answered). A choose-all-that-apply dimension is
written as ";"-joined categories, its majority the categories at least two
raters chose, and each of its categories is also scored as a yes/no item
("<dimension>: <category>") in the agreement.

agreement.md and agreement.json: per item, each pair's agreement, Cohen's
kappa and confusion table (versions both answered), and Fleiss' kappa over
the three (versions all answered).
"""

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rate import RULEBOOK, load_rulebook, read_jsonl  # noqa: E402

FIELDS = ("id", "campaign", "mode", "setting", "chain", "version", "base_version")
FIELDS += ("operation", "origin_model", "status", "score", "score_se")


def load_ratings(path, sha):
    """(rater name, {version id: labels or None}, lines of other rulebooks)."""
    latest, other, names = {}, 0, set()
    for r in read_jsonl(path):
        if r["rulebook_sha"] != sha:
            other += 1
            continue
        names.add(r["model"])
        latest[r["id"]] = r["labels"] if r["valid"] else None
    if len(names) > 1:
        raise SystemExit(f"{path}: more than one model {sorted(names)}")
    return (names.pop() if names else Path(path).stem), latest, other


def majority(values, min_votes=2):
    """The value at least `min_votes` of the given (non-None) values share."""
    counts = Counter(v for v in values if v is not None)
    top = counts.most_common(1)
    return top[0][0] if top and top[0][1] >= min_votes else None


def items(dims, labels):
    """{item: value} of one rater's labels for one version: each choose-one
    dimension, and each category of a choose-all-that-apply one as yes/no."""
    out = {}
    for name, dim in dims.items():
        if dim["multi"]:
            for c in dim["categories"]:
                out[f"{name}: {c}"] = (
                    None if labels is None else ("yes" if c in labels[name] else "no")
                )
        else:
            out[name] = None if labels is None else labels[name]
    return out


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
    """{"pairs": [...], "fleiss": {...}} for one item, from {rater: {version:
    value}}."""
    raters = list(per_rater)
    versions = sorted(set().union(*[set(v) for v in per_rater.values()]))
    pairs = []
    for r1, r2 in combinations(raters, 2):
        both = [
            (per_rater[r1].get(v), per_rater[r2].get(v))
            for v in versions
            if per_rater[r1].get(v) is not None and per_rater[r2].get(v) is not None
        ]
        a, b = [x for x, _ in both], [y for _, y in both]
        confusion = Counter(f"{x} | {y}" for x, y in both)
        pairs.append(
            {
                "raters": [r1, r2],
                "n": len(both),
                "agreement": sum(x == y for x, y in both) / len(both) if both else None,
                "cohen_kappa": cohen_kappa(a, b),
                "confusion": dict(sorted(confusion.items())),
            }
        )
    full = [
        [per_rater[r].get(v) for r in raters]
        for v in versions
        if all(per_rater[r].get(v) is not None for r in raters)
    ]
    fleiss = fleiss_kappa(full) if len(raters) >= 3 else None
    return {"pairs": pairs, "fleiss": {"n": len(full), "kappa": fleiss}}


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def report_md(results, sha):
    lines = [f"# Rater agreement\n\nRulebook sha256 {sha[:12]}.\n"]
    for item, res in results.items():
        lines.append(f"## {item}\n")
        lines.append(
            f"Fleiss' kappa {fmt(res['fleiss']['kappa'])} (n {res['fleiss']['n']})\n"
        )
        lines.append("| raters | n | agreement | Cohen's kappa |\n|---|---|---|---|")
        for p in res["pairs"]:
            lines.append(
                f"| {p['raters'][0]} / {p['raters'][1]} | {p['n']} |"
                f" {fmt(p['agreement'])} | {fmt(p['cohen_kappa'])} |"
            )
        for p in res["pairs"]:
            rows = sorted({k.split(" | ")[0] for k in p["confusion"]})
            cols = sorted({k.split(" | ")[1] for k in p["confusion"]})
            lines.append(
                f"\nConfusion, rows {p['raters'][0]}, columns {p['raters'][1]}:\n"
            )
            lines.append("| | " + " | ".join(cols) + " |")
            lines.append("|---" * (len(cols) + 1) + "|")
            for r in rows:
                cells = [str(p["confusion"].get(f"{r} | {c}", 0)) for c in cols]
                lines.append(f"| {r} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def aggregate(versions, ratings_files, rulebook=RULEBOOK):
    """(table rows, agreement results, rulebook sha)."""
    _, sha, dims = load_rulebook(rulebook)
    raters = {}
    for path in ratings_files:
        name, latest, other = load_ratings(path, sha)
        if other:
            print(
                f"{path}: {other} lines of another rulebook left out", file=sys.stderr
            )
        raters[name] = latest
    rows, per_item = [], {}
    for v in versions:
        row = {k: v.get(k) for k in FIELDS}
        labels = {r: raters[r].get(v["id"]) for r in raters}
        for name, dim in dims.items():
            for r, lab in labels.items():
                value = None if lab is None else lab[name]
                row[f"{name} [{r}]"] = (
                    ";".join(value) if dim["multi"] and value else value
                )
            if dim["multi"]:
                chosen = [
                    c
                    for c in dim["categories"]
                    if majority(
                        [
                            None if lab is None else c in lab[name]
                            for lab in labels.values()
                        ]
                    )
                ]
                row[f"{name} [majority]"] = ";".join(chosen)
            else:
                row[f"{name} [majority]"] = majority(
                    [None if lab is None else lab[name] for lab in labels.values()]
                )
        rows.append(row)
        for r, lab in labels.items():
            for item, value in items(dims, lab).items():
                per_item.setdefault(item, {q: {} for q in raters})[r][v["id"]] = value
    return rows, {item: agreement(pr) for item, pr in per_item.items()}, sha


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
    with open(out / "labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "agreement.json").write_text(json.dumps(results, indent=1))
    (out / "agreement.md").write_text(report_md(results, sha))
    print(f"{len(rows)} versions, {len(results)} items to {out}")


if __name__ == "__main__":
    main()
