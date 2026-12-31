"""lineages.tsv of the one-change campaigns -> one row per chain and step."""

import pandas as pd
import pandera.pandas as pa

from shared.sources import campaigns, tsv
from shared.vocabulary import EXPERIMENTS, MODELS, ROUNDS

SCHEMA = pa.DataFrameSchema(
    {
        "run": pa.Column(str),
        "campaign": pa.Column(str),
        "round": pa.Column(str, pa.Check.isin(ROUNDS)),
        "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
        "model": pa.Column(str, pa.Check.isin(MODELS)),
        "lineage": pa.Column(str),
        "changes": pa.Column(int, pa.Check.ge(0)),
        "version": pa.Column(str),
        "best_so_far": pa.Column(str),
        "best_reevaluated": pa.Column(float),
        "best_reevaluated_se": pa.Column(float),
        "kept": pa.Column(bool),
    },
    unique=["run", "campaign", "lineage", "changes"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    frames = []
    for found in campaigns(sources["reevaluation"]):
        if found["mode"] != "one_change":
            continue
        lineages = tsv(found["dir"] / "lineages.tsv")
        frames.append(
            pd.DataFrame(
                {
                    **{k: found[k] for k in ("run", "campaign", "round")},
                    **{k: found[k] for k in ("experiment", "model")},
                    "lineage": lineages.lineage,
                    "changes": lineages.generation - 1,
                    "version": lineages.version_this_generation,
                    "best_so_far": lineages.best_so_far,
                    "best_reevaluated": lineages.reevaluated,
                    "best_reevaluated_se": lineages.reevaluated_se,
                    "kept": lineages.best_so_far == lineages.version_this_generation,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
