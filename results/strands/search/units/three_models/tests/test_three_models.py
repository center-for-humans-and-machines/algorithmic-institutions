import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.three_models.unit import compute

PARAMS = {"round": "three_model", "level": 0.95, "n_resamples": 200, "seed": 0}


def test_mean_over_chains_and_band(frames):
    stats = compute(frames, PARAMS)["exp2"]
    glm = stats["glm_5_3"]
    assert glm["mean"] == pytest.approx([60, 62.5, 64])
    assert glm["low"][-1] <= glm["final"]["mean"] <= glm["high"][-1]
    assert glm["zero_shot"]["selected"]["score"] == 62
    assert stats["never_punishing"] == 60
    assert glm["selected"]["score"] == 65 and glm["selected"]["changes"] == 2


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/three_models")
