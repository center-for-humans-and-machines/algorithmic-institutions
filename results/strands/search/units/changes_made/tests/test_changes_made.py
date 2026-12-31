import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.changes_made.unit import compute

PARAMS = {"round": "extended", "early": [2, 2], "late": [3, 3]}


def test_changes_by_feature_kind_and_operation(frames):
    stats = compute(frames, PARAMS)["exp2"]
    assert (stats["changes"], stats["kept"]) == (9, 8)
    assert stats["by_kind"]["first punishment"] == {"n": 3, "kept": 3, "kept_share": 1}
    assert stats["by_kind"]["rated"]["kept"] == 5
    assert stats["by_operation"]["add"]["share"] == pytest.approx(6 / 9)
    rated = stats["rated"]
    assert rated["n"] == 6 and rated["share"]["round dependence"] == 0.5
    assert rated["kept_share"]["round dependence"] == pytest.approx(2 / 3)
    assert rated["early"]["share"]["round dependence"] == 1
    assert rated["late"]["share"]["round dependence"] == 0
    per_change = stats["per_change"]
    assert per_change["rated"] == [0, 3, 3]
    assert per_change["count"]["round dependence"] == [0, 3, 0]


def test_the_selected_chain_step_by_step(frames):
    chain = compute(frames, PARAMS)["exp2"]["selected_chain"]
    assert chain["lineage"].endswith("exp2-x-3")
    assert [s["best_so_far"] for s in chain["steps"]] == [63, 66, 69]
    assert chain["steps"][0]["kind"] == "first punishment"
    assert chain["steps"][1]["features"] == ["round dependence"]
    assert chain["first_kept_touching"]["round dependence"] == 2


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/changes_made")
