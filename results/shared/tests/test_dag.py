import json
from pathlib import Path

import pytest

from shared import dag, paths
from shared.dag import Node


def node(node_id, kind, strand, inputs=(), **spec):
    return Node(node_id, kind, strand, Path(node_id), {"inputs": list(inputs), **spec})


def test_committed_dag_json_is_current():
    assert json.loads(paths.DAG_JSON.read_text()) == dag.as_json(dag.load())


def test_fig2_resolves_its_upstream_in_order():
    order = [n.id for n in dag.upstream(dag.load(), "figures/fig2")]
    assert order.index("search/generate/reevaluation") < order.index(
        "search/preprocess/chains"
    )
    assert order.index("search/preprocess/labels") < order.index(
        "search/units/features_over_changes"
    )
    assert order[-1] == "figures/fig2"


@pytest.mark.parametrize(
    "bad, message",
    [
        (node("search/units/b", "unit", "search", ["search/units/a"]), "cannot read"),
        (
            node("other/units/b", "unit", "other", ["search/preprocess/p"]),
            "another strand",
        ),
        (node("figures/f", "figure", None, ["search/preprocess/p"]), "units only"),
        (node("tables/t", "table", None, supports="figures/none"), "supports unknown"),
    ],
)
def test_check_rejects(bad, message):
    nodes = {
        "search/preprocess/p": node("search/preprocess/p", "preprocess", "search"),
        "search/units/a": node("search/units/a", "unit", "search"),
        bad.id: bad,
    }
    with pytest.raises(ValueError, match=message):
        dag.check(nodes)
