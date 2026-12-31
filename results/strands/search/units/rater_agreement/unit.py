"""How far the three raters agree on the features."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from shared import style
from shared.vocabulary import FEATURES, ITEMS, LABEL


def _value(rows: pd.DataFrame, measure: str, column: str):
    found = rows[rows.measure == measure][column]
    return found.iloc[0] if len(found) else None


def item(rows: pd.DataFrame) -> dict:
    features = {}
    for feature, own in rows[rows.feature != "all"].groupby("feature"):
        pairs = own[own.measure == "pair"]
        features[feature] = {
            "fleiss_kappa": _value(own, "fleiss", "kappa"),
            "n": _value(own, "fleiss", "n"),
            "pair_agreement_mean": pairs.agreement.mean(),
            "pair_kappa_min": pairs.kappa.min(),
            "pair_kappa_max": pairs.kappa.max(),
        }
    overall = rows[rows.feature == "all"]
    pairs = overall[overall.measure == "pooled_pair"]
    return {
        "features": features,
        "pooled_fleiss_kappa": _value(overall, "pooled_fleiss", "kappa"),
        "n": _value(overall, "pooled_fleiss", "n"),
        "mean_feature_fleiss_kappa": _value(overall, "mean_feature_fleiss", "kappa"),
        "exact_all": _value(overall, "exact_all", "agreement"),
        "pairs": {
            r.raters: {"agreement": r.agreement, "kappa": r.kappa}
            for r in pairs.itertuples()
        },
    }


def compute(frames: dict, params: dict) -> dict:
    agreement = frames["agreement"]
    consistency = agreement[agreement.measure == "consistency"].iloc[0]
    stats = {kind: item(agreement[agreement["item"] == kind]) for kind in ITEMS}
    stats["consistency"] = {"n": consistency.n, "rate": consistency.agreement}
    return stats


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Fleiss' kappa per feature, rule and change items side by side."""
    y = np.arange(len(FEATURES))
    for offset, kind in ((-0.18, "rule"), (0.18, "change")):
        kappas = [
            stats[kind]["features"].get(f, {}).get("fleiss_kappa") for f in FEATURES
        ]
        values = [np.nan if k is None else k for k in kappas]
        colour = style.CHAINS if kind == "rule" else style.ZERO_SHOT
        ax.barh(y + offset, values, height=0.34, color=colour, label=f"{kind} items")
    ax.set_yticks(y, [LABEL[f] for f in FEATURES])
    ax.invert_yaxis()
    ax.set_xlabel("Fleiss' kappa")
    ax.legend()
