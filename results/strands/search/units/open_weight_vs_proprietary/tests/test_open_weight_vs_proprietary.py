import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.open_weight_vs_proprietary.unit import compute


def test_paired_difference_and_gain_ratio(frames):
    stats = compute(frames, {"round": "extended"})["exp2"]
    assert stats["difference"]["difference"] == pytest.approx(-2)
    assert stats["difference"]["paired"] and stats["difference"]["slices"] == 3
    assert stats["gain_ratio"] == pytest.approx(9 / 11)


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/open_weight_vs_proprietary")
