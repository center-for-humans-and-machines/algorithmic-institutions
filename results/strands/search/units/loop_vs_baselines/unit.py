"""The loop of one change at a time against never punishing and first attempts."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from shared import inference, style
from shared.sources import pool, score, select
from shared.vocabulary import EXPERIMENTS


def experiment(frames: dict, name: str, round_: str) -> dict:
    """Every comparison of one experiment."""
    chains, versions = (
        select(frames[k], round=round_, experiment=name) for k in ("chains", "versions")
    )
    slices, references = frames["slices"], frames["references"]
    curves = chains.pivot(index="lineage", columns="changes", values="best_reevaluated")
    one, zero_shot = (
        versions[versions["mode"] == m] for m in ("one_change", "zero_shot")
    )
    run, zs_run = one.run.iloc[0], zero_shot.run.iloc[0]
    selected, zs_selected = (
        one[one.selected].iloc[0],
        zero_shot[zero_shot.selected].iloc[0],
    )
    seed = chains.query("changes == 0").version.iloc[0]
    reference = references[references.experiment == name].set_index(
        ["run", "reference"]
    )
    best_chain = chains[chains.lineage == selected.lineage].merge(
        one[["stem", "reevaluated", "status"]], left_on="version", right_on="stem"
    )
    points = [
        {
            "changes": int(p.changes),
            "score": None if pd.isna(p.reevaluated) else p.reevaluated,
            "kept": bool(p.kept),
            "best_so_far": p.best_reevaluated,
            "status": p.status,
        }
        for p in best_chain.sort_values("changes").itertuples()
        if p.changes > 0
    ]
    final = curves[curves.columns.max()]
    zs_scores = zero_shot.query("status == 'scored'").reevaluated
    stopped = one[one.status.isin(["cut", "not_run"])].lineage.unique()
    rl = reference.loc[reference.index.get_level_values("reference") == "rl_deployed"]
    return {
        "chains": len(curves),
        "max_changes": int(curves.columns.max()),
        "never_punishing": score(reference.loc[(run, "zero")]),
        "proprietary": score(reference.xs("proprietary", level="reference").iloc[0]),
        "rl": score(rl.iloc[0]) if len(rl) else None,
        "mean": curves.mean().tolist(),
        "median": curves.median().tolist(),
        "min": curves.min().tolist(),
        "max": curves.max().tolist(),
        "curves": {lineage: row.tolist() for lineage, row in curves.iterrows()},
        "final": {
            "mean": final.mean(),
            "median": final.median(),
            "min": final.min(),
            "max": final.max(),
            "above_zero_shot": int((final > zs_selected.reevaluated).sum()),
        },
        "selected": {
            **score(selected),
            "lineage": selected.lineage,
            "changes": int(selected.changes),
            "vs_never_punishing": inference.paired_difference(
                pool(slices, run, selected.stem), pool(slices, run, seed)
            ),
            "vs_zero_shot": inference.paired_difference(
                pool(slices, run, selected.stem), pool(slices, zs_run, zs_selected.stem)
            ),
        },
        "best_chain": {
            "lineage": selected.lineage,
            "points": points,
            "kept": sum(p["kept"] for p in points),
            "not_kept": sum(not p["kept"] and p["score"] is not None for p in points),
            "no_score": sum(p["score"] is None for p in points),
        },
        "zero_shot": {
            "rules": len(zero_shot),
            "scored": len(zs_scores),
            "scores": sorted(zs_scores.tolist()),
            "median": zs_scores.median(),
            "max": zs_scores.max(),
            "selected": score(zs_selected),
            "vs_never_punishing": inference.paired_difference(
                pool(slices, zs_run, zs_selected.stem), pool(slices, run, seed)
            ),
        },
        "stopped_chains": sorted(stopped),
    }


def compute(frames: dict, params: dict) -> dict:
    return {name: experiment(frames, name, params["round"]) for name in EXPERIMENTS}


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Every chain's best rule so far, their mean, the selected chain, zero-shot."""
    s = stats[cfg["experiment"]]
    x = np.arange(s["max_changes"] + 1)
    best = s["best_chain"]["lineage"]
    for lineage, curve in s["curves"].items():
        if lineage != best:
            ax.plot(x, curve, color=style.CHAINS, lw=0.5, alpha=0.3)
    ax.plot(x, s["mean"], color=style.CHAINS, lw=1.2, ls="--")
    ax.plot(x, s["curves"][best], color="0.1", lw=1.4, zorder=4)
    for p in s["best_chain"]["points"]:
        if p["score"] is not None:
            face = "0.1" if p["kept"] else "white"
            ax.plot(
                p["changes"],
                p["score"],
                "o",
                ms=3.6,
                mfc=face,
                mec="0.1",
                mew=0.8,
                zorder=5,
            )
    scores = s["zero_shot"]["scores"]
    jitter = np.random.default_rng(1).uniform(-0.28, 0.28, len(scores))
    ax.plot(
        -1.5 + jitter, scores, "D", ms=2.4, mfc=style.ZERO_SHOT, mec="#7a5200", mew=0.3
    )
    lines = {
        "proprietary": (s["proprietary"], "best rule, proprietary model"),
        "zero_shot": (s["zero_shot"]["selected"], "best first attempt"),
        "never_punishing": (s["never_punishing"], "never punishing"),
        "rl": (s["rl"], "RL manager, own seeds"),
    }
    # where each label goes: below its line or above, and its right end in axes fraction
    place = {"never_punishing": (True, 1), **cfg.get("labels", {})}
    for key, (reference, label) in lines.items():
        if reference:
            y = reference["score"]
            below, x = place.get(key, (False, 1))
            style.reference_line(ax, y, f"{label} ({y:.1f})", below, x)
    ax.set_xlim(-2.2, s["max_changes"] + 0.6)
    ticks = list(range(0, s["max_changes"] + 1, 2 if s["max_changes"] > 10 else 1))
    ax.set_xticks([-1.5, *ticks], ["zero-\nshot", *map(str, ticks)])
    ax.set_xlabel("Changes made")
    ax.set_ylabel("Common good")
    if "legend" in cfg:
        ax.legend(handles=handles(s["chains"]), labelspacing=0.25, **cfg["legend"])


def handles(chains: int) -> list:
    return [
        Line2D([], [], color="0.1", lw=1.4, label="chain of the selected rule"),
        Line2D(
            [],
            [],
            color=style.CHAINS,
            lw=1.2,
            ls="--",
            label=f"mean of the {chains} chains",
        ),
        Line2D(
            [], [], color=style.CHAINS, lw=0.5, alpha=0.5, label="individual chains"
        ),
        Line2D([], [], color="0.1", marker="o", ls="", ms=3.6, label="change kept"),
        Line2D(
            [],
            [],
            color="0.1",
            marker="o",
            ls="",
            ms=3.6,
            mfc="white",
            label="change not kept",
        ),
        Line2D(
            [],
            [],
            marker="D",
            ls="",
            ms=2.4,
            mfc=style.ZERO_SHOT,
            mec="#7a5200",
            label="zero-shot rules",
        ),
    ]
