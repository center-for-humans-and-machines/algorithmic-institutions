"""Captions, results text and tables, rendered from the units' statistics."""

from pathlib import Path

import jinja2
import pandas as pd

NONE = "n/a"  # a statistic without a value (no cases), as opposed to a missing field
FILTERS = {
    "num": lambda x, digits=1: (
        NONE if x is None else f"{x:.{digits}f}".replace("-", "−")
    ),
    "pct": lambda x, digits=0: NONE if x is None else f"{100 * x:.{digits}f}%",
    "p": lambda x: "< 0.001" if x < 0.001 else f"= {x:.3f}",
}


def render(template: Path, stats: dict) -> str:
    """Fill a `text.md.j2` with each unit's statistics; a missing field fails."""
    env = jinja2.Environment(
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        extensions=["jinja2.ext.do"],
    )
    env.filters.update(FILTERS)
    return env.from_string(template.read_text()).render(**stats)


def markdown_table(frame: pd.DataFrame) -> str:
    """A pipe table of the frame's columns and string values."""
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |"]
    lines.append("|" + "---|" * len(frame.columns))
    for row in frame.astype(str).itertuples(index=False):
        lines.append("| " + " | ".join(cell.replace("|", "/") for cell in row) + " |")
    return "\n".join(lines)
