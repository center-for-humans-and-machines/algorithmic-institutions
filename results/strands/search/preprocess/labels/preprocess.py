"""labels.tsv of the labelling -> one row per version, item and feature."""

import pandas as pd
import pandera.pandas as pa

from shared.vocabulary import EXPERIMENTS, FEATURES, ITEMS, MODES, NO_FEATURE

SCHEMA = pa.DataFrameSchema(
    {
        "stem": pa.Column(str),
        "run": pa.Column(str),
        "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
        "mode": pa.Column(str, pa.Check.isin(MODES)),
        "item": pa.Column(str, pa.Check.isin(ITEMS)),
        "feature": pa.Column(str, pa.Check.isin([*FEATURES, NO_FEATURE])),
        "named": pa.Column(bool),
    },
    unique=["stem", "item", "feature"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    """Unfold each majority set (';'-joined) into one yes or no per feature."""
    labels = pd.read_csv(
        sources["labels"] / "labels.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    rows = []
    for version in labels.to_dict("records"):
        for item in ITEMS:
            majority = version.get(f"{item} [majority]", "")
            named = set(majority.split(";")) if majority else None
            if named is None:
                continue
            for feature in (*FEATURES, NO_FEATURE):
                rows.append(
                    {
                        "stem": version["id"].split("/")[-1],
                        "run": version["run"],
                        "experiment": version["setting"],
                        "mode": version["mode"].replace("-", "_"),
                        "item": item,
                        "feature": feature,
                        "named": feature in named,
                    }
                )
    return pd.DataFrame(rows, columns=list(SCHEMA.columns))
