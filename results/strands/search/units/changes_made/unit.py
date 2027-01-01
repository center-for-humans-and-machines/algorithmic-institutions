"""The changes the chains made: features touched, early and late, and what was kept."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from shared import style
from shared.sources import select
from shared.vocabulary import CHANGE_KINDS, EXPERIMENTS, FEATURES, LABEL, OPERATIONS

TOUCHED = (*FEATURES, "none of these")


def _kept(frame: pd.DataFrame) -> dict:
    n = len(frame)
    kept = int(frame.kept.sum())
    return {"n": n, "kept": kept, "kept_share": kept / n if n else None}


def _shares(rated: pd.DataFrame, low: int, high: int) -> dict:
    window = rated[rated.changes.between(low, high)]
    n = len(window)
    return {
        "changes": [low, high],
        "n": n,
        "share": {f: window[f].mean() if n else None for f in TOUCHED},
    }


def selected_chain(chains, versions, changes, touched) -> dict:
    """After each change of the selected rule's chain: the best rule so far's score,
    and the change's kind, operation, features touched and whether it was kept."""
    selected = versions[(versions["mode"] == "one_change") & versions.selected]
    lineage = selected.lineage.iloc[0]
    chain = chains[chains.lineage == lineage].sort_values("changes")
    chain = chain.merge(
        versions[["stem", "status", "reevaluated"]], left_on="version", right_on="stem"
    ).merge(changes, on="stem", how="left")
    steps = []
    for row in chain[chain.changes > 0].itertuples():
        named = touched.loc[row.stem] if row.stem in touched.index else None
        features = (
            None if named is None else [f for f in FEATURES if named.get(f, False)]
        )
        steps.append(
            {
                "changes": int(row.changes),
                "version": row.stem,
                "status": row.status,
                "score": None if pd.isna(row.reevaluated) else row.reevaluated,
                "kept": bool(row.kept),
                "best_so_far": row.best_reevaluated,
                "kind": None if pd.isna(row.change_kind) else row.change_kind,
                "operation": None if pd.isna(row.operation) else row.operation,
                "features": features,
            }
        )
    kept = [s for s in steps if s["kept"]]
    first = {
        f: next((s["changes"] for s in kept if f in (s["features"] or [])), None)
        for f in FEATURES
    }
    return {
        "lineage": lineage,
        "selected": selected.stem.iloc[0],
        "steps": steps,
        "kept": kept,
        "first_kept_touching": first,
    }


def experiment(frames: dict, name: str, params: dict) -> dict:
    chains, versions = (
        select(frames[k], round=params["round"], experiment=name)
        for k in ("chains", "versions")
    )
    changes = select(frames["changes"], experiment=name)
    labels = select(frames["labels"], experiment=name, item="change")
    touched = labels.pivot(index="stem", columns="feature", values="named")
    made = changes.merge(
        chains[["version", "changes", "kept"]], left_on="stem", right_on="version"
    )
    rated = made[made.change_kind == "rated"].join(
        touched[list(TOUCHED)], on="stem", how="inner"
    )
    per_change = rated.groupby("changes")[list(TOUCHED)]
    numbers = range(1, int(chains.changes.max()) + 1)
    counts = per_change.sum().reindex(numbers)
    sizes = rated.groupby("changes").size().reindex(numbers, fill_value=0)
    return {
        "changes": len(made),
        **{k: v for k, v in _kept(made).items() if k != "n"},
        "by_kind": {k: _kept(made[made.change_kind == k]) for k in CHANGE_KINDS},
        "by_operation": {
            op: {
                **_kept(made[made.operation == op]),
                "share": (made.operation == op).mean(),
            }
            for op in OPERATIONS
        },
        "rated": {
            "n": len(rated),
            "unlabelled": int((made.change_kind == "rated").sum() - len(rated)),
            "share": {f: rated[f].mean() for f in TOUCHED},
            "kept_share": {f: rated[rated[f]].kept.mean() for f in TOUCHED},
            "touching": {f: int(rated[f].sum()) for f in TOUCHED},
            "early": _shares(rated, *params["early"]),
            "late": _shares(rated, *params["late"]),
        },
        "per_change": {
            "changes": list(numbers),
            "rated": sizes.tolist(),
            "count": {f: counts[f].fillna(0).astype(int).tolist() for f in TOUCHED},
            "share": {
                f: (counts[f] / sizes.replace(0, np.nan)).tolist() for f in TOUCHED
            },
        },
        "selected_chain": selected_chain(chains, versions, changes, touched),
    }


def compute(frames: dict, params: dict) -> dict:
    return {name: experiment(frames, name, params) for name in EXPERIMENTS}


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Share of rated changes touching each feature (colour) and their number (text),
    per change number."""
    s = stats[cfg["experiment"]]["per_change"]
    start = next(i for i, n in enumerate(s["rated"]) if n)  # change 1 is not rated
    columns = s["changes"][start:]
    rated = s["rated"][start:]
    share = np.array([s["share"][f][start:] for f in FEATURES], dtype=float)
    image = ax.imshow(
        100 * share, aspect="auto", cmap="Blues", vmin=0, vmax=100, origin="upper"
    )
    for i, f in enumerate(FEATURES):
        for j, count in enumerate(s["count"][f][start:]):
            if rated[j]:
                dark = share[i, j] > 0.55
                ax.text(
                    j,
                    i,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="white" if dark else style.TEXT,
                )
    ax.set_yticks(range(len(FEATURES)), [LABEL[f] for f in FEATURES])
    ax.set_xticks(range(len(columns)), [str(c) for c in columns])
    ax.tick_params(length=0, labelsize=6)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Change (number of changes made)")
    top = ax.secondary_xaxis("top")
    top.set_xticks(range(len(columns)), [str(n) for n in rated])
    top.tick_params(length=0, labelsize=5)
    top.set_xlabel("Rated changes", fontsize=6)
    if "colorbar" in cfg:
        bar = ax.figure.colorbar(image, cax=cfg["colorbar"])
        bar.set_label("Rated changes touching\nthe feature (%)", fontsize=6)
        bar.ax.tick_params(labelsize=5)
