"""The works the agents cite, and how many versions and chains cite each."""

import pandas as pd
from matplotlib.axes import Axes

from shared import style
from shared.sources import select
from shared.vocabulary import EXPERIMENTS, MODES


def label(work: pd.Series) -> str:
    """'<first author> et al., <year>' of a resolved work, its citation otherwise."""
    if not work.found:
        return work.title
    others = " et al." if work.authors > 1 else ""
    return f"{work.first_author}{others}, {int(work.year)}"


def group(cited: pd.DataFrame, top: int) -> dict:
    versions = cited.drop_duplicates("stem")
    works = cited.dropna(subset=["work"])
    counts = works.groupby("work").agg(
        versions=("stem", "nunique"),
        chains=("lineage", "nunique"),
        found=("found", "first"),
        first_author=("first_author", "first"),
        authors=("authors", "first"),
        year=("year", "first"),
        title=("title", "first"),
        doi=("doi", "first"),
    )
    counts = counts.sort_values(["versions", "chains"], ascending=False).head(top)
    return {
        "versions": len(versions),
        "any_source": int((versions.source == "note").sum()),
        "absent": int((versions.source == "absent").sum()),
        "works": int(works.work.nunique()),
        "found": int(works.drop_duplicates("work").found.sum()),
        "top": [
            {
                "work": work,
                "label": label(row),
                "title": row.title,
                "year": None if pd.isna(row.year) else int(row.year),
                "doi": None if pd.isna(row.doi) else row.doi,
                "versions": int(row.versions),
                "share": row.versions / len(versions),
                "chains": int(row.chains),
            }
            for work, row in counts.iterrows()
        ],
    }


def compute(frames: dict, params: dict) -> dict:
    versions = select(frames["versions"], round=params["round"])
    cited = frames["citations"].merge(
        versions[["stem", "experiment", "mode", "lineage"]], on="stem", how="inner"
    )
    return {
        name: {
            mode: group(select(cited, experiment=name, mode=mode), params["top"])
            for mode in MODES
        }
        for name in EXPERIMENTS
    }


def draw(ax: Axes, stats: dict, cfg: dict) -> None:
    """Share of versions citing each of the most cited works."""
    top = stats[cfg["experiment"]][cfg.get("mode", "one_change")]["top"]
    ax.barh(range(len(top)), [100 * w["share"] for w in top], color=style.CHAINS)
    ax.set_yticks(range(len(top)), [w["label"] for w in top])
    ax.invert_yaxis()
    ax.set_xlabel("Versions citing the work (%)")
