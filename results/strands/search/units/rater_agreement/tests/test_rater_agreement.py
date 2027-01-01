import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.rater_agreement.unit import compute


def test_agreement_is_read_per_item_and_feature(frames):
    stats = compute(frames, {})
    assert stats["rule"]["pooled_fleiss_kappa"] == 0.7
    assert stats["change"]["features"]["fixed standard"]["fleiss_kappa"] == 0.5
    assert stats["rule"]["features"]["flat amount"][
        "pair_agreement_mean"
    ] == pytest.approx(0.9)
    assert stats["consistency"] == {"n": 20, "rate": 0.75}


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/rater_agreement")
