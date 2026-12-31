"""Experiment 1: rules against the RL manager, as shares of its gain."""

from matplotlib.axes import Axes

from shared import inference, style
from shared.sources import score, select


def compute(frames: dict, params: dict) -> dict:
    round_ = params["round"]
    versions = select(
        frames["versions"], round=round_, experiment="exp1", mode="one_change"
    )
    chains = select(frames["chains"], round=round_, experiment="exp1")
    references = frames["references"].query("experiment == 'exp1'")
    run = versions.run.iloc[0]
    rl = score(references.query("reference == 'rl_deployed'").iloc[0])
    zero = score(select(references, run=run, reference="zero").iloc[0])
    final = chains[chains.changes == chains.changes.max()].best_reevaluated
    rules = {
        "selected": score(versions[versions.selected].iloc[0]),
        "proprietary": score(references.query("reference == 'proprietary'").iloc[0]),
        "chains_mean": {"stem": None, "score": final.mean(), "se": final.sem()},
    }
    gain = rl["score"] - zero["score"]
    compared = {
        name: {
            **rule,
            "vs_rl": inference.unpaired_difference(
                rule["score"], rule["se"], rl["score"], rl["se"]
            ),
            "share_of_rl_gain": (rule["score"] - zero["score"]) / gain,
        }
        for name, rule in rules.items()
    }
    return {
        "rl": rl,
        "never_punishing": zero,
        "rl_gain": gain,
        "paired": False,
        **compared,
    }


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Share of the RL manager's gain over never punishing reached by each rule."""
    names = ["selected", "proprietary", "chains_mean"]
    shares = [100 * stats[n]["share_of_rl_gain"] for n in names]
    ax.barh(range(3), shares, color=style.CHAINS, height=0.5)
    ax.axvline(100, color=style.RL, lw=0.8)
    ax.set_yticks(range(3), ["selected rule", "proprietary rule", "mean of chains"])
    ax.set_xlabel("Share of the RL manager's gain (%)")
