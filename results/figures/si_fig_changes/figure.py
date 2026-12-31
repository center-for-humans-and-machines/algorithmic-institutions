"""Supplementary figure: features the rated changes touch, per change, per setting."""

from matplotlib.figure import Figure

from shared import style
from shared.vocabulary import EXPERIMENTS, LABEL


def compose(units: dict, params: dict) -> Figure:
    changes = units["changes_made"]
    fig = style.figure(183, 120)
    for i, (experiment, letter) in enumerate(zip(EXPERIMENTS, "ab")):
        top = 7 + 58 * i
        ax = style.axes(fig, 34, top, 128, 40)
        bar = style.axes(fig, 166, top, 2.5, 40)
        style.panel_label(fig, 2, top - 5, letter, LABEL[experiment].capitalize())
        if changes.stats is None:
            style.pending(ax, "labelling of the extended run")
            bar.set_axis_off()
        else:
            cfg = {"experiment": experiment, "colorbar": bar}
            changes.draw(ax, changes.stats, cfg)
    return fig
