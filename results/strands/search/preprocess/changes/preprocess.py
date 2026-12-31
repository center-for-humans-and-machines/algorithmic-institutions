"""labels.tsv of the labelling -> one row per rated change of a one-change chain."""

import pandas as pd
import pandera.pandas as pa

from shared.vocabulary import CHANGE_KINDS, EXPERIMENTS, OPERATIONS

SCHEMA = pa.DataFrameSchema(
    {
        "stem": pa.Column(str, unique=True),
        "run": pa.Column(str),
        "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
        "version": pa.Column(int),
        "base_version": pa.Column(int),
        "change_kind": pa.Column(str, pa.Check.isin(CHANGE_KINDS)),
        "operation": pa.Column(str, pa.Check.isin(OPERATIONS), nullable=True),
        "consistent": pa.Column(str, pa.Check.isin(["True", "False", "n/a"])),
    },
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    labels = pd.read_csv(
        sources["labels"] / "labels.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    labels = labels[labels["mode"] == "one-change"]
    frame = pd.DataFrame(
        {
            "stem": labels["id"].str.split("/").str[-1],
            "run": labels["run"],
            "experiment": labels["setting"],
            "version": labels["version"].astype(int),
            "base_version": labels["base_version"].astype(int),
            "change_kind": labels["change_kind"],
            "operation": labels["operation"].replace("", None),
            "consistent": labels["consistent"].replace("", "n/a"),
        }
    )
    return frame.reset_index(drop=True)
