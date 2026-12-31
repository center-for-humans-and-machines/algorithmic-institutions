"""Re-evaluation versions.tsv and the campaign's rows.json -> one row per version."""

import json
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from shared.sources import campaigns, tsv
from shared.vocabulary import (
    CAMPAIGN_STATUS,
    EXPERIMENTS,
    MODELS,
    MODES,
    ROUNDS,
    STATUSES,
)

CAMPAIGN = {
    "run": pa.Column(str),
    "campaign": pa.Column(str),
    "round": pa.Column(str, pa.Check.isin(ROUNDS)),
    "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
    "model": pa.Column(str, pa.Check.isin(MODELS)),
    "mode": pa.Column(str, pa.Check.isin(MODES)),
}
SCHEMA = pa.DataFrameSchema(
    {
        **CAMPAIGN,
        "lineage": pa.Column(str),
        "changes": pa.Column(int, pa.Check.ge(0)),
        "stem": pa.Column(str),
        "status": pa.Column(str, pa.Check.isin(STATUSES)),
        "recorded": pa.Column(float, nullable=True),
        "recorded_se": pa.Column(float, nullable=True),
        "reevaluated": pa.Column(float, nullable=True),
        "reevaluated_se": pa.Column(float, nullable=True),
        "selected": pa.Column(bool),
    },
    unique=["run", "campaign", "stem"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    """Every campaign's versions; status from the campaign, scores re-evaluated."""
    frames = []
    for found in campaigns(sources["reevaluation"]):
        folder: Path = found["dir"]
        versions = tsv(folder / "versions.tsv").drop_duplicates("stem")
        rows = folder.parents[1] / "campaign" / f"{found['campaign']}.rows.json"
        status = {r["stem"]: r["status"] for r in json.loads(rows.read_text())}
        selected = json.loads((folder / "summary.json").read_text())["selected"]["stem"]
        attributes = {k: v for k, v in found.items() if k != "dir"}
        frames.append(
            versions.assign(
                **attributes,
                changes=versions.generation - 1,
                status=versions.stem.map(status).map(CAMPAIGN_STATUS),
                selected=versions.stem == selected,
            )
        )
    columns = list(SCHEMA.columns)
    return pd.concat(frames)[columns].reset_index(drop=True)
