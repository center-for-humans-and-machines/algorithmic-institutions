"""Figure style shared by every figure: fonts, colours, millimetre layout."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

MM = 1 / 25.4
TEXT, MUTED, REFERENCE = "black", "#5c5b57", "0.45"
# Okabe-Ito
CHAINS, ZERO_SHOT, RL = "#0072B2", "#E69F00", "#CC79A7"
COLOR = {
    "deepseek_v4_1": "#0072B2",
    "glm_5_3": "#D55E00",
    "mistral_5_flash": "#009E73",
    "fixed standard": "#0072B2",
    "relative standard": "#56B4E9",
    "graded amount": "#E69F00",
    "flat amount": "#F0E442",
    "limit on amount": "#999999",
    "round dependence": "#009E73",
    "switching dependence": "#D55E00",
    "history dependence": "#CC79A7",
}
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def figure(width_mm: float, height_mm: float) -> Figure:
    """A figure of exact size in the shared style."""
    mpl.rcParams.update(RC)
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def axes(
    fig: Figure, left: float, top: float, width: float, height: float, **kwargs: object
) -> Axes:
    """Axes placed in millimetres from the figure's top-left corner."""
    w, h = fig.get_size_inches() / MM
    rect = [left / w, 1 - (top + height) / h, width / w, height / h]
    return fig.add_axes(rect, **kwargs)


def panel_label(
    fig: Figure, left: float, top: float, letter: str, title: str = ""
) -> None:
    """Bold panel letter and optional title, in millimetres from the top-left."""
    w, h = fig.get_size_inches() / MM
    kwargs = {"fontweight": "bold", "ha": "left", "va": "top"}
    fig.text(left / w, 1 - top / h, letter, fontsize=8, **kwargs)
    fig.text((left + 3.5) / w, 1 - top / h, title, fontsize=7.5, **kwargs)


def reference_line(
    ax: Axes, y: float, label: str, below: bool = False, x: float = 1
) -> None:
    """A dotted horizontal line with its label at the right end."""
    ax.axhline(y, color=REFERENCE, lw=0.7, ls=":", zorder=0)
    ax.annotate(
        label,
        (x, y),
        xycoords=("axes fraction", "data"),
        xytext=(0, -2 if below else 2),
        textcoords="offset points",
        ha="right",
        va="top" if below else "bottom",
        fontsize=5.8,
        color="0.15",
        bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 0.4},
        zorder=6,
    )


def pending(ax: Axes, what: str) -> None:
    """An empty panel that says what it is waiting for."""
    kwargs = {"ha": "center", "va": "center", "color": MUTED, "transform": ax.transAxes}
    ax.text(0.5, 0.5, f"pending:\n{what}", **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])


def save(fig: Figure, pdf: Path) -> None:
    """Write the PDF and a PNG preview next to it."""
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".png"))
    plt.close(fig)
