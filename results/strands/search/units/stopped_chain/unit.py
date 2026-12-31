"""A chain stopped before its last version: what happened to its versions."""

from matplotlib.axes import Axes

from shared import style
from shared.sources import score, select
from shared.vocabulary import STATUSES


def compute(frames: dict, params: dict) -> dict:
    one = select(
        frames["versions"], round=params["round"], experiment=params["experiment"]
    )
    stopped = sorted(one[one.status.isin(["cut", "not_run"])].lineage.unique())
    lineage = stopped[0]
    versions = select(one, lineage=lineage).query("changes > 0")
    chain = select(frames["chains"], lineage=lineage)
    best = chain.loc[chain.changes.idxmax(), "best_so_far"]
    numbers = {
        status: (versions[versions.status == status].changes + 1).tolist()
        for status in STATUSES
    }
    finished = numbers["scored"] + numbers["failed"]
    row = versions[versions.stem == best].iloc[0]
    return {
        "lineage": lineage,
        "stopped_chains": len(stopped),
        "versions": len(versions),
        "counts": {status: len(found) for status, found in numbers.items()},
        "numbers": numbers,
        "last_finished": max(finished),
        "best": {**score(row), "version": int(row.changes) + 1},
    }


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """One coloured cell per version, by status."""
    colours = {
        "scored": style.CHAINS,
        "failed": "#D55E00",
        "cut": "0.5",
        "not_run": "0.85",
    }
    for status, found in stats["numbers"].items():
        ax.bar(
            found, 1, width=0.9, color=colours[status], label=status.replace("_", " ")
        )
    ax.set_yticks([])
    ax.set_xlabel("Version")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.3))
