"""Supplementary figure: Figure 2 for experiment 1, with the RL manager."""

from matplotlib.figure import Figure

from shared.panels import search_figure


def compose(units: dict, params: dict) -> Figure:
    return search_figure(units, params["experiment"])
