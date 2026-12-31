"""The proprietary-model campaigns' versions.tsv and summary.json -> a frame."""

import json

import pandas as pd
import pandera.pandas as pa

from shared.sources import tsv
from shared.vocabulary import EXPERIMENTS

SCHEMA = pa.DataFrameSchema(
    {
        "campaign": pa.Column(str),
        "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
        "lineage": pa.Column(str),
        "generation": pa.Column(int),
        "stem": pa.Column(str),
        "status": pa.Column(str),
        "recorded": pa.Column(float, nullable=True),
        "reevaluated": pa.Column(float, nullable=True),
        "reevaluated_se": pa.Column(float, nullable=True),
        "first_best": pa.Column(bool),
        "final_best": pa.Column(bool),
    },
    unique=["campaign", "stem"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    folder = sources["proprietary_reference"]
    frames = []
    for summary in sorted(folder.glob("*.summary.json")):
        campaign = summary.name.split(".")[0]
        info = json.loads(summary.read_text())
        versions = tsv(folder / f"{campaign}.versions.tsv")
        frames.append(
            versions.assign(
                campaign=campaign,
                experiment="exp2" if info["slices"] == 15 else "exp1",
                first_best=versions.stem == info["first_generation_best"],
                final_best=versions.stem == info["final_best"],
            )
        )
    frame = pd.concat(frames, ignore_index=True).reindex(columns=list(SCHEMA.columns))
    return frame.astype({"generation": int, "recorded": float, "reevaluated": float})
