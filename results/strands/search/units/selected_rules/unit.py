"""The two selected rules: parameters, and what their code does with these values."""

import numpy as np
from matplotlib.axes import Axes

from shared import style
from shared.vocabulary import EXPERIMENTS


def _parameters(rule) -> dict:
    return {
        row.param: {
            "value": int(row.value) if row.type == "int" else row.value,
            "type": row.type,
            "definition": row.definition,
            "range": [row.low, row.high],
            "log": bool(row.log),
        }
        for row in rule.itertuples()
    }


def two_groups(v: dict, params: dict) -> dict:
    """The exp2 rule's code, worked out for its values."""

    def rate(t: int) -> float:
        if t % 4 == 3:
            return 0.0
        return v["slope"] + v["dose"] * max((v["taper"] - t) / v["taper"], 0) / 20

    rates = [rate(t) for t in range(params["rounds"])]
    return {
        "window": 4,
        "target": {
            "pull": v["pull"],
            "norm": v["norm"],
            "at_group_mean": {
                str(m): (1 - v["pull"]) * m + v["pull"] * v["norm"]
                for m in params["group_means"]
            },
        },
        "rate": rates,
        "truce_rounds": [t for t in range(params["rounds"]) if t % 4 == 3],
        "dose_gone_from": int(v["taper"]),
        "late_rate": v["slope"],
        "cap_shortfall_round_0": params["cap"] / rates[0],
        "smallest_late_shortfall": 1 / v["slope"],
    }


def one_group_raw(v: dict, t: int, c: float, rounds: int) -> float:
    """The exp1 rule's raw punishment of a valid player contributing c in round t."""
    shortfall = max(v["threshold"] - c, 0)
    cut = min(v["deep_cut"], v["threshold"])
    deep = max(cut - c, 0)
    fade = min(max(rounds - t - v["last_rounds"], 0), 1)
    start = max(rounds - v["last_rounds"], 1)
    w = max(start - t, 0) / start
    front = 1 + 0.75 * w * w
    dose = min(max((start - t) / max(start - 7, 1), 0), 1)
    surcharge = v["deep_boost"] * front * deep * deep / max(cut, 1) ** 2
    return (v["slope"] * dose * shortfall + surcharge) * fade


def one_group(v: dict, params: dict) -> dict:
    rounds = params["rounds"]
    start = rounds - int(v["last_rounds"])
    raw = {
        str(t): {
            str(c): one_group_raw(v, t, c, rounds)
            for c in params["table_contributions"]
        }
        for t in params["table_rounds"]
    }
    return {
        "punishing_rounds": [0, start - 1],
        "free_rounds": int(v["last_rounds"]),
        "threshold": int(v["threshold"]),
        "deep_cut": int(v["deep_cut"]),
        "full_dose_through": 7,
        "dose": {
            str(t): min(max((start - t) / max(start - 7, 1), 0), 1)
            for t in range(start)
        },
        "front_load": {
            str(t): 1 + 0.75 * ((start - t) / start) ** 2 for t in (0, start)
        },
        "max_surcharge": v["deep_boost"] * 1.75,
        "punishment": {
            t: {c: int(min(max(x, 0), params["cap"])) for c, x in row.items()}
            for t, row in raw.items()
        },
    }


def compute(frames: dict, params: dict) -> dict:
    stats = {"rounds": params["rounds"], "cap": params["cap"]}
    for name in EXPERIMENTS:
        rule = frames["rules"][frames["rules"].experiment == name]
        values = dict(zip(rule.param, rule.value))
        works = two_groups if name == "exp2" else one_group
        stats[name] = {
            "stem": rule.stem.iloc[0],
            "parameters": _parameters(rule),
            "code": rule.code.iloc[0],
            "does": works(values, params),
        }
    return stats


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Two groups: punishment per point of shortfall by round. One group: punishment by
    contribution, one line per round."""
    s = stats[cfg["experiment"]]["does"]
    if cfg["experiment"] == "exp2":
        ax.bar(np.arange(len(s["rate"])), s["rate"], color=style.CHAINS)
        ax.set_xlabel("Round")
        ax.set_ylabel("Punishment per point of shortfall")
        return
    for t, row in s["punishment"].items():
        ax.plot([int(c) for c in row], list(row.values()), "-o", ms=2, label=t)
    ax.set_xlabel("Contribution")
    ax.set_ylabel("Punishment")
    ax.legend(title="Round", fontsize=5)
