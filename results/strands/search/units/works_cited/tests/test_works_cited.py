import pandas as pd
import pytest

from shared.testing import assert_committed_stats_reproduced
from strands.search.units.works_cited.unit import compute, label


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
    assert top["label"] == "Fehr & Gaechter (2000)"
    assert (chains["no_work"], chains["median_works"]) == (5, 0)
    assert chains["no_work_share"] == pytest.approx(5 / 9)
    assert (top["versions"], top["chains"]) == (3, 1)
    assert top["share"] == pytest.approx(3 / 9)
    assert stats["zero_shot"]["absent"] == 4
    checked = chains["checked"]
    assert chains["citations"] == 4
    assert (checked["real"]["citations"], checked["untraceable"]["versions"]) == (3, 1)


@pytest.mark.parametrize(
    "names, expected",
    [
        ("Fehr", "Fehr (2000)"),
        ("Herrmann;Thöni;Gächter", "Herrmann, Thöni & Gächter (2000)"),
        ("A;B;C;D;E;F", "A et al. (2000)"),
    ],
)
def test_labels_as_in_a_reference_list(names, expected):
    work = pd.Series({"found": True, "last_names": names, "year": 2000.0})
    assert label(work) == expected


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/works_cited")
