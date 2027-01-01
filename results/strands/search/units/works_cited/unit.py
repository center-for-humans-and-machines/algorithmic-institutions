"""The works the agents cite, and how many versions and chains cite each."""

import pandas as pd
from matplotlib.axes import Axes

from shared import style
from shared.sources import select
from shared.vocabulary import EXPERIMENTS, MODES

CLASSES = ["real", "altered_title", "untraceable", "fragment"]
MAX_NAMED = 5  # authors named in a label; more get 'et al.'


def label(work: pd.Series) -> str:
    """A resolved work as in a reference list: 'Fehr (2000)', 'Fehr & Gächter (2000)',
    'Herrmann, Thöni & Gächter (2008)', '<first> et al. (<year>)' from 6 authors; an
    unresolved one as cited. A resolved work without authors keeps its title."""
    if not work.found:
        return work.title
    if not isinstance(work.last_names, str):
        return f"{work.title} ({int(work.year)})"
    names = work.last_names.split(";")
    if len(names) > MAX_NAMED:
        authors = f"{names[0]} et al."
    elif len(names) > 1:
        authors = ", ".join(names[:-1]) + f" & {names[-1]}"
    else:
        authors = names[0]
    return f"{authors} ({int(work.year)})"


def group(cited: pd.DataFrame, top: int) -> dict:
    versions = cited.drop_duplicates("stem")
    works = cited.dropna(subset=["work"])
    per_version = (
        works.groupby("stem").work.nunique().reindex(versions.stem, fill_value=0)
    )
    counts = works.groupby("work").agg(
        versions=("stem", "nunique"),
        chains=("lineage", "nunique"),
        found=("found", "first"),
        last_names=("last_names", "first"),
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
        "no_work": int((per_version == 0).sum()),
        "no_work_share": (per_version == 0).mean(),
        "median_works": per_version.median(),
        "median_works_citing": per_version[per_version > 0].median(),
        "works": int(works.work.nunique()),
        "found": int(works.drop_duplicates("work").found.sum()),
        "citations": len(works),
        "checked": {
            name: {
                "citations": int((works.checked == name).sum()),
                "share": (works.checked == name).mean(),
                "versions": int(works[works.checked == name].stem.nunique()),
            }
            for name in CLASSES
        },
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
