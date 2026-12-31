"""Every location the results pipeline reads or writes."""

import os
from pathlib import Path

SHARED_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SHARED_DIR.parent
REPO_ROOT = RESULTS_DIR.parent
DAG_JSON = RESULTS_DIR / "dag.json"


def data_dir() -> Path:
    """Pulled sources and derived frames: <strand>/runs/, <strand>/derived/."""
    return Path(os.environ.get("PF_RESULTS_DATA", RESULTS_DIR / "data"))


def output_dir(node_dir: Path) -> Path:
    """Where a unit, figure or table writes: its `output/` unless tests redirect it."""
    root = os.environ.get("PF_RESULTS_OUTPUT")
    return (
        Path(root) / node_dir.relative_to(RESULTS_DIR) if root else node_dir / "output"
    )
