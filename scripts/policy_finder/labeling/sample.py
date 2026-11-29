"""A stratified random sample of labelled versions for the human check.

    python sample.py --labels labels.csv --versions versions.jsonl
        --out sample.json [--dimension "changed feature"] [--per-stratum 2] [--seed 0]

Strata: the model that wrote the version (origin_model), its mode, and its
majority label of --dimension (default: the rulebook's first choose-one
dimension; "none" when the raters do not agree). From each stratum
--per-stratum versions (all when fewer), drawn with --seed. Writes JSON: the
settings and, per drawn version, its stratum, all its fields and notes, and
every rater's labels with the majorities.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rate import RULEBOOK, load_rulebook, read_jsonl  # noqa: E402


def draw(rows, dimension, per_stratum, seed):
    """{stratum: [rows]}, each stratum's rows drawn in a fixed order."""
    strata = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        key = (
            row["origin_model"],
            row["mode"],
            row.get(f"{dimension} [majority]") or "none",
        )
        strata.setdefault(key, []).append(row)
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
    parser.add_argument("--dimension")
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rulebook", default=str(RULEBOOK))
    args = parser.parse_args()
    _, sha, dims = load_rulebook(args.rulebook)
    dimension = args.dimension or next(n for n, d in dims.items() if not d["multi"])
    with open(args.labels, newline="") as f:
        rows = list(csv.DictReader(f))
    versions = {v["id"]: v for v in read_jsonl(args.versions)}
    drawn = draw(rows, dimension, args.per_stratum, args.seed)
    out = {
        "rulebook_sha": sha,
        "dimension": dimension,
        "per_stratum": args.per_stratum,
        "seed": args.seed,
        "items": [
            {
                "stratum": list(key),
                "version": versions[row["id"]],
                "labels": {k: v for k, v in row.items() if "[" in k},
            }
            for key, members in drawn.items()
            for row in members
        ],
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out['items'])} versions from {len(drawn)} strata to {args.out}")


if __name__ == "__main__":
    main()
