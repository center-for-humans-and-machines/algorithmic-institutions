import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.loop_vs_baselines.unit import compute


def test_known_chains_are_summarised(frames):
    stats = compute(frames, {"round": "extended"})["exp2"]
    assert stats["mean"] == pytest.approx([60, 62, 191 / 3, 66])
    assert stats["curves"]["pfoc-exp2-glm53-glm53-ext-oc20x20-exp2-x-1"] == [
        60,
        61,
        61,
        63,
    ]
    assert stats["selected"]["score"] == 69
    assert [p["best_so_far"] for p in stats["best_chain"]["points"]] == [63, 66, 69]
    assert stats["selected"]["vs_never_punishing"]["difference"] == pytest.approx(9)
    assert stats["selected"]["vs_zero_shot"]["difference"] == pytest.approx(7)
    assert stats["zero_shot"]["median"] == 61.25
    assert stats["final"]["above_zero_shot"] == 3
    assert stats["proprietary"]["score"] == 71 and stats["rl"] is None
    exp1 = compute(frames, {"round": "extended"})["exp1"]
    assert exp1["stopped_chains"] == ["pfoc-exp1-glm53-glm53-ext-oc20x20-exp1-x-2"]
    assert exp1["rl"]["score"] == 640


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/loop_vs_baselines")
