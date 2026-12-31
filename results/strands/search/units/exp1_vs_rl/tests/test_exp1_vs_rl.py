import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.exp1_vs_rl.unit import compute


def test_share_of_the_rl_gain(frames):
    stats = compute(frames, {"round": "extended"})
    assert stats["rl_gain"] == pytest.approx(52)
    assert stats["selected"]["share_of_rl_gain"] == pytest.approx(120 / 52)
    assert stats["proprietary"]["share_of_rl_gain"] == pytest.approx(42 / 52)
    assert stats["chains_mean"]["score"] == pytest.approx((628 + 608 + 708) / 3)
    assert stats["selected"]["vs_rl"]["se"] == pytest.approx((0.2**2 + 0.3**2) ** 0.5)
    assert stats["paired"] is False
    assert stats["zero_shot_best"]["share_of_rl_gain"] == pytest.approx(2 / 52)
    assert stats["zero_shot_median"]["share_of_rl_gain"] == pytest.approx(1.25 / 52)
    assert stats["zero_shot_median"]["vs_rl"] is None


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/exp1_vs_rl")
