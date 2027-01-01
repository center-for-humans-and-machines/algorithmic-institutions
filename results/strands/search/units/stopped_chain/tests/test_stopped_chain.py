from shared.testing import assert_committed_stats_reproduced
from strands.search.units.stopped_chain.unit import compute


def test_versions_are_counted_by_status(frames):
    stats = compute(frames, {"round": "extended", "experiment": "exp1"})
    assert stats["lineage"].endswith("exp1-x-2") and stats["stopped_chains"] == 1
    assert stats["counts"] == {"scored": 1, "failed": 1, "cut": 1, "not_run": 1}
    assert stats["numbers"]["cut"] == [4] and stats["last_finished"] == 3
    assert stats["best"]["version"] == 2 and stats["best"]["score"] == 608


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/stopped_chain")
