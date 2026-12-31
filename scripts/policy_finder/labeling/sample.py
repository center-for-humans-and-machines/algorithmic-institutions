"""A stratified random sample of rated items for the human check.

    python sample.py --labels labels.tsv --versions versions.jsonl
        --out sample.json [--per-stratum 2] [--seed 0]

The items are every version's rule and every rated change. Strata: the
item's kind (rule or change), the model that wrote the version
(origin_model), its mode, and the item's majority features ("none" when no
two raters answered). From each stratum --per-stratum items (all when
fewer), drawn with --seed. Writes JSON: the settings and, per drawn item,
its stratum, the message the raters received, every rater's features and
the majority, and the version's fields and notes.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rate import RULEBOOK, items_of, load_rulebook, read_jsonl  # noqa: E402


def item_rows(rows):
    """(kind, row) for every version's rule and every rated change."""
    for row in rows:
        yield "rule", row
        if row.get("change_kind") == "rated":
            yield "change", row


def draw(rows, per_stratum, seed):
    """{stratum: [(kind, row)]}, each stratum drawn in a fixed order."""
    strata = {}
    for kind, row in sorted(item_rows(rows), key=lambda x: (x[1]["id"], x[0])):
        key = (
            kind,
            row["origin_model"],
            row["mode"],
            row.get(f"{kind} [majority]") or "none",
        )
        strata.setdefault(key, []).append((kind, row))
    rng = random.Random(seed)
    return {
        key: rng.sample(members, min(per_stratum, len(members)))
        for key, members in sorted(strata.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", required=True)
    parser.add_argument("--versions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rulebook", default=str(RULEBOOK))
    args = parser.parse_args()
    _, sha, _ = load_rulebook(args.rulebook)
    with open(args.labels, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    versions = {v["id"]: v for v in read_jsonl(args.versions)}
    drawn = draw(rows, args.per_stratum, args.seed)
    items = []
    for key, members in drawn.items():
        for kind, row in members:
            version = versions[row["id"]]
            message = next(i["message"] for i in items_of(version) if i["kind"] == kind)
            labels = {k: v for k, v in row.items() if k.startswith(f"{kind} [")}
            items.append(
                {
                    "stratum": list(key),
                    "kind": kind,
                    "message": message,
                    "labels": labels,
                    "version": version,
                }
            )
    out = {
        "rulebook_sha": sha,
        "per_stratum": args.per_stratum,
        "seed": args.seed,
        "items": items,
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(items)} items from {len(drawn)} strata to {args.out}")


if __name__ == "__main__":
    main()
