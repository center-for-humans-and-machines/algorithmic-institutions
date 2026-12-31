"""slices.tsv of each campaign and of the proprietary campaigns -> one frame."""

import pandas as pd
import pandera.pandas as pa

from shared.sources import tsv

SCHEMA = pa.DataFrameSchema(
    {
        "run": pa.Column(str),
        "campaign": pa.Column(str),
        "stem": pa.Column(str),
        "slice": pa.Column(int, pa.Check.ge(0)),
        "pool": pa.Column(float),
        "pool_se": pa.Column(float),
    },
    unique=["run", "campaign", "stem", "slice"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    frames = [
        tsv(path).assign(run=path.parts[-4], campaign=path.parts[-2])
        for path in sorted(sources["reevaluation"].glob("*/reevaluate/*/slices.tsv"))
    ]
    for path in sorted(sources["proprietary_reference"].glob("*.slices.tsv")):
        campaign = path.name.split(".")[0]
        frames.append(tsv(path).assign(run=campaign, campaign=campaign))
    return pd.concat(frames, ignore_index=True)[list(SCHEMA.columns)]
