"""What a policy-finder run folder holds, read from its and its campaigns' names."""

import re
from pathlib import Path

import pandas as pd

from .vocabulary import MODEL_TAG


def campaigns(runs: Path) -> list:
    """One dict per re-evaluated agent campaign under `runs`: names, folder."""
    found = []
    for folder in sorted(runs.glob("*/reevaluate/*")):
        run, campaign = folder.parts[-3], folder.name
        if not (folder / "versions.tsv").exists():
            continue  # a reference re-evaluated on its own, such as the RL manager
        found.append(
            {
                "run": run,
                "campaign": campaign,
                "round": "extended" if "-ext-" in run else "three_model",
                "experiment": re.search(r"exp\d", campaign).group(0),
                "model": MODEL_TAG[run.split("-")[0]],
                "mode": "zero_shot" if "zero-shot" in campaign else "one_change",
                "dir": folder,
            }
        )
    return found


def select(frame: pd.DataFrame, **equal: object) -> pd.DataFrame:
    """The rows whose columns equal the given values."""
    mask = pd.Series(True, index=frame.index)
    for column, value in equal.items():
        mask &= frame[column] == value
    return frame[mask]


def pool(slices: pd.DataFrame, run: str, stem: str) -> pd.Series:
    """A version's common pool per slice of its re-evaluation, indexed by slice."""
    rows = slices[(slices.run == run) & (slices.stem == stem)]
    return rows.set_index("slice")["pool"]


def score(row: pd.Series) -> dict:
    """Stem, re-evaluated score and standard error of a version or reference row."""
    if "reevaluated" in row.index:
        return {"stem": row.stem, "score": row.reevaluated, "se": row.reevaluated_se}
    return {"stem": row.get("stem"), "score": row.score, "se": row.se}


def tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_values=["NA"])
