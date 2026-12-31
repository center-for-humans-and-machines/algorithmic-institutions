import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.works_cited.unit import compute


def test_works_are_counted_per_version_and_chain(frames):
    stats = compute(frames, {"round": "extended", "top": 5})["exp2"]
    chains = stats["one_change"]
    assert (
        chains["versions"],
        chains["any_source"],
        chains["works"],
        chains["found"],
    ) == (9, 4, 2, 1)
    top = chains["top"][0]
    assert top["label"] == "Fehr et al., 2000"
    assert (top["versions"], top["chains"]) == (3, 1)
    assert top["share"] == pytest.approx(3 / 9)
    assert stats["zero_shot"]["absent"] == 4


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/works_cited")
