"""The three open-weight models at 10 changes, with a bootstrap band over chains."""

import numpy as np
from matplotlib.axes import Axes

from shared import inference, style
from shared.sources import score, select
from shared.vocabulary import EXPERIMENTS, LABEL, MODELS


def model(chains, versions, params: dict) -> dict:
    curves = chains.pivot(index="lineage", columns="changes", values="best_reevaluated")
    low, high = inference.mean_band(
        curves.to_numpy(), params["level"], params["n_resamples"], params["seed"]
    )
    final = curves[curves.columns.max()]
    zero_shot = versions.query("mode == 'zero_shot' and status == 'scored'")
    selected = versions[(versions["mode"] == "one_change") & versions.selected]
    return {
        "selected": {
            **score(selected.iloc[0]),
            "changes": int(selected.changes.iloc[0]),
        },
        "chains": len(curves),
        "mean": curves.mean().tolist(),
        "low": low.tolist(),
        "high": high.tolist(),
        "final": {
            "mean": final.mean(),
            "low": low[-1],
            "high": high[-1],
            "median": final.median(),
            "min": final.min(),
            "max": final.max(),
        },
        "zero_shot": {
            "rules": len(zero_shot),
            "median": zero_shot.reevaluated.median(),
            "max": zero_shot.reevaluated.max(),
            "selected": score(zero_shot[zero_shot.selected].iloc[0]),
        },
    }


def compute(frames: dict, params: dict) -> dict:
    stats = {"level": params["level"]}
    for name in EXPERIMENTS:
        chains, versions = (
            select(frames[k], round=params["round"], experiment=name)
            for k in ("chains", "versions")
        )
        stats[name] = {
            "max_changes": int(chains.changes.max()),
            "never_punishing": chains.query("changes == 0").best_reevaluated.iloc[0],
            **{
                m: model(
                    chains[chains.model == m], versions[versions.model == m], params
                )
                for m in MODELS
            },
        }
    return stats


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Mean over chains per model with its bootstrap band."""
    s = stats[cfg["experiment"]]
    x = np.arange(s["max_changes"] + 1)
    for m in MODELS:
        ax.fill_between(
            x, s[m]["low"], s[m]["high"], color=style.COLOR[m], alpha=0.13, lw=0
        )
        ax.plot(x, s[m]["mean"], color=style.COLOR[m], lw=1.3, label=LABEL[m])
    for y in cfg.get("lines", []):
        ax.axhline(y, color=style.REFERENCE, lw=0.7, ls=":", zorder=0)
    ax.set_xticks(range(0, s["max_changes"] + 1, 2))
    ax.set_xlabel("Changes made")
    ax.legend(loc="lower right", handlelength=1.8)
