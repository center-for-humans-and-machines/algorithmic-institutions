"""Figure 2: the extended run's chains, their features, the three models (exp. 2)."""

from matplotlib.figure import Figure

from shared.panels import search_figure


def compose(units: dict, params: dict) -> Figure:
    return search_figure(units, params["experiment"])
