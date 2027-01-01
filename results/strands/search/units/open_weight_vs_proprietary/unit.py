"""The open-weight winner against the proprietary-model rule, on common seeds."""

import numpy as np
from matplotlib.axes import Axes

from shared import inference, style
from shared.sources import pool, score, select
from shared.vocabulary import EXPERIMENTS


def experiment(frames: dict, name: str, round_: str) -> dict:
    versions = select(
        frames["versions"], round=round_, experiment=name, mode="one_change"
    )
    references, slices = frames["references"], frames["slices"]
    open_weight = versions[versions.selected].iloc[0]
    proprietary = select(references, experiment=name, reference="proprietary").iloc[0]
    seed = versions.query("changes == 0").stem.iloc[0]
    run = open_weight.run
    pools = {
        "open_weight": pool(slices, run, open_weight.stem),
        "proprietary": pool(slices, proprietary.run, proprietary.stem),
        "never_punishing": pool(slices, run, seed),
    }
    campaign = select(frames["proprietary"], campaign=proprietary.run)
    first = campaign[campaign.first_best].iloc[0]
    pools["proprietary_first"] = pool(slices, first.campaign, first.stem)
    gains = {
        rule: inference.paired_difference(pools[rule], pools["never_punishing"])
        for rule in ("open_weight", "proprietary", "proprietary_first")
        if len(pools[rule])
    }
    first_rules = campaign[campaign.generation == 1]
    later = campaign[campaign.generation > 1]
    return {
        "open_weight": {**score(open_weight), "gain": gains["open_weight"]},
        "proprietary": {**score(proprietary), "gain": gains["proprietary"]},
        "proprietary_first": {
            **score(first),
            "recorded": first.recorded,
            "best_recorded": bool(first.recorded == first_rules.recorded.max()),
            "gain": gains.get("proprietary_first"),
        },
        "proprietary_campaign": {
            "campaign": proprietary.run,
            "first_rules": len(first_rules),
            "generations": int(campaign.generation.max()) - 1,
            "lineages_continued": int(later.lineage.nunique()),
            "versions": len(campaign),
            "scored": int((campaign.status == "scored").sum()),
        },
        "difference": inference.paired_difference(
            pools["open_weight"], pools["proprietary"]
        ),
        "gain_ratio": gains["open_weight"]["difference"]
        / gains["proprietary"]["difference"],
    }


def compute(frames: dict, params: dict) -> dict:
    return {name: experiment(frames, name, params["round"]) for name in EXPERIMENTS}


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Each rule's gain over never punishing with its 95% interval."""
    s = stats[cfg["experiment"]]
    for x, rule in enumerate(("open_weight", "proprietary")):
        gain = s[rule]["gain"]
        error = np.array(
            [
                [gain["difference"] - gain["ci_low"]],
                [gain["ci_high"] - gain["difference"]],
            ]
        )
        ax.errorbar(x, gain["difference"], yerr=error, fmt="o", color=style.TEXT, ms=3)
    ax.set_xticks([0, 1], ["GLM-5.3", "proprietary"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Gain over never punishing")
