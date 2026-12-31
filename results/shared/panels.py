"""The layout Figure 2 and its experiment-1 counterpart share."""

from matplotlib.figure import Figure

from . import style
from .vocabulary import LABEL

# panel a's reference labels: (below the line, right end in axes fraction)
LABELS = {
    "exp1": {"rl": (False, 0.5), "zero_shot": (True, 1), "never_punishing": (False, 1)}
}


def search_figure(units: dict, experiment: str) -> Figure:
    """a, the extended run's chains; b, features of the best rules; c, three models."""
    loop, models = units["loop_vs_baselines"], units["three_models"]
    features = units["features_over_changes"]
    chains = loop.stats[experiment]["chains"]
    fig = style.figure(183, 126)
    a = style.axes(fig, 13, 7, 100, 47)
    legend = {"loc": "lower right", "bbox_to_anchor": (1, 0.1)}
    labels = LABELS.get(experiment, {})
    loop.draw(
        a, loop.stats, {"experiment": experiment, "legend": legend, "labels": labels}
    )
    title = f"GLM-5.3, {chains} chains of one change at a time, {LABEL[experiment]}"
    style.panel_label(fig, 2, 2, "a", title)
    c = style.axes(fig, 128, 7, 52, 47, sharey=a)
    lines = [
        loop.stats[experiment][k]["score"] for k in ("never_punishing", "proprietary")
    ]
    models.draw(c, models.stats, {"experiment": experiment, "lines": lines})
    c.tick_params(labelleft=False)
    style.panel_label(fig, 120, 2, "c", "Open-weight models, 10 chains each")
    b = style.axes(fig, 13, 76, 100, 40)
    style.panel_label(
        fig, 2, 69, "b", "Features contained in each chain's best rule so far"
    )
    if features.stats is None:
        style.pending(b, "labelling of the extended run")
    else:
        legend = {
            "loc": "center left",
            "bbox_to_anchor": (1.08, 0.5),
            "title": "Feature (b)",
        }
        features.draw(b, features.stats, {"experiment": experiment, "legend": legend})
    return fig
