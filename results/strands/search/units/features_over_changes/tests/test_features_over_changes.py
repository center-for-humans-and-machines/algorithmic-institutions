import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.features_over_changes.unit import compute


def test_share_of_chains_whose_best_rule_contains_a_feature(frames):
    stats = compute(frames, {"round": "extended"})["exp2"]
    assert stats["share"]["fixed standard"] == [0, 1, 1, 1]
    assert stats["share"]["round dependence"] == pytest.approx([0, 0, 2 / 3, 1])
    assert stats["labelled_chains"] == [3, 3, 3, 3]
    assert stats["zero_shot"]["share"]["fixed standard"] == 1
    assert stats["zero_shot"]["count"]["fixed standard"] == 4
    assert stats["selected"]["features"] == ["fixed standard", "round dependence"]


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/features_over_changes")
