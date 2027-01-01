"""Test helpers shared by the units."""

import json

import pytest

from . import dag, run


def flat(value: object, path: str = "") -> dict:
    """Every leaf of nested dicts and lists, by its path."""
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return {path: value}
    return {k: v for key, item in items for k, v in flat(item, f"{path}/{key}").items()}


def assert_committed_stats_reproduced(unit: str) -> None:
    """Recompute a unit from its derived frames; compare with its committed stats."""
    nodes = dag.load()
    node = nodes[unit]
    needed = [node.outputs[0], *(nodes[i].outputs[0] for i in node.inputs)]
    if not all(path.exists() for path in needed):
        pytest.skip(
            f"{unit}: stats.json not committed yet or derived frames not pulled"
        )
    computed = flat(run.unit_stats(node, nodes))
    committed = flat(json.loads(node.outputs[0].read_text()))
    assert computed == pytest.approx(committed, rel=1e-6, nan_ok=True)
