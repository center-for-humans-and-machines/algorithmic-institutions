"""Each campaign's references.tsv, the proprietary rules, the RL manager -> a frame."""

import json
import re

import pandas as pd
import pandera.pandas as pa

from shared.sources import tsv
from shared.vocabulary import EXPERIMENTS

SCHEMA = pa.DataFrameSchema(
    {
        "run": pa.Column(str),
        "campaign": pa.Column(str),
        "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
        "reference": pa.Column(str),
        "stem": pa.Column(str, nullable=True),
        "score": pa.Column(float),
        "se": pa.Column(float),
        "slices": pa.Column(int),
        "common_seeds": pa.Column(bool),
    },
    unique=["run", "campaign", "reference"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    """Campaign references, then the RL manager and the proprietary rules."""
    runs, proprietary = sources["reevaluation"], sources["proprietary_reference"]
    frames = []
    for folder in sorted(runs.glob("*/reevaluate/*")):
        references = tsv(folder / "references.tsv")
        experiment = re.search(r"exp\d", folder.name).group(0)
        frames.append(
            references.assign(
                run=folder.parts[-3], campaign=folder.name, experiment=experiment
            )
        )
    for summary in sorted(proprietary.glob("*.summary.json")):
        campaign = summary.name.split(".")[0]
        info = json.loads(summary.read_text())
        versions = tsv(proprietary / f"{campaign}.versions.tsv").set_index("stem")
        best = versions.loc[info["final_best"]]
        experiment = "exp2" if info["slices"] == 15 else "exp1"
        row = {"run": campaign, "campaign": campaign, "experiment": experiment}
        row.update(
            reference="proprietary", stem=info["final_best"], score=best.reevaluated
        )
        row.update(se=best.reevaluated_se, slices=info["slices"], common_seeds=True)
        frames.append(pd.DataFrame([row]))
    columns = list(SCHEMA.columns)
    frame = pd.concat(frames, ignore_index=True).reindex(columns=columns)
    return frame.astype({"common_seeds": bool, "slices": int})
