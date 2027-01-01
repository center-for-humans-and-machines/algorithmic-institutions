"""Which features the chains' best rules so far contain, over the changes made."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from shared import style
from shared.sources import select
from shared.vocabulary import EXPERIMENTS, FEATURES, LABEL


def experiment(chains: pd.DataFrame, labels: pd.DataFrame, versions) -> dict:
    rules = labels.query("item == 'rule'").pivot(
        index="stem", columns="feature", values="named"
    )
    seeds = chains.query("changes == 0").best_so_far.unique()
    rules = pd.concat([rules, pd.DataFrame(False, index=seeds, columns=rules.columns)])
    held = chains.join(rules[list(FEATURES)], on="best_so_far", how="inner")
    shares = held.groupby("changes")[list(FEATURES)].mean()
    zero_shot = labels.query("item == 'rule' and mode == 'zero_shot'")
    zs_shares = zero_shot.groupby("feature").named.mean()
    zs_counts = zero_shot.groupby("feature").named.sum()
    selected = versions[(versions["mode"] == "one_change") & versions.selected]
    stem = selected.stem.iloc[0]
    return {
        "selected": {
            "stem": stem,
            "features": [f for f in FEATURES if rules.loc[stem, f]],
        },
        "changes": shares.index.tolist(),
        "labelled_chains": held.groupby("changes").size().tolist(),
        "share": {f: shares[f].tolist() for f in FEATURES},
        "final": {f: shares[f].iloc[-1] for f in FEATURES},
        "zero_shot": {
            "rules": zero_shot.stem.nunique(),
            "share": {f: zs_shares.get(f, np.nan) for f in FEATURES},
            "count": {f: int(zs_counts.get(f, 0)) for f in FEATURES},
        },
    }


def compute(frames: dict, params: dict) -> dict:
    stats = {}
    for name in EXPERIMENTS:
        chains = select(frames["chains"], round=params["round"], experiment=name)
        labels = select(frames["labels"], experiment=name)
        versions = select(frames["versions"], round=params["round"], experiment=name)
        stats[name] = experiment(chains, labels, versions)
    return stats


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """One line per feature: share of chains whose best rule so far contains it."""
    s = stats[cfg["experiment"]]
    for feature in FEATURES:
        share = 100 * np.array(s["share"][feature], dtype=float)
        ax.plot(
            s["changes"],
            share,
            "-o",
            color=style.COLOR[feature],
            lw=1.1,
            ms=1.8,
            label=LABEL[feature],
        )
    ax.set_ylim(-3, 103)
    ax.set_yticks(range(0, 101, 25))
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Changes made")
    ax.set_ylabel("Chains whose best rule\ncontains the feature (%)")
    if "legend" in cfg:
        ax.legend(**cfg["legend"])
