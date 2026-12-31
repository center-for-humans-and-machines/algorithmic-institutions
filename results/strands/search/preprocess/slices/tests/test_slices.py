import pytest


def test_slice_means_are_the_scores(frames):
    slices, versions = frames["slices"], frames["versions"]
    means = slices.groupby(["run", "stem"]).pool.mean()
    scored = (
        versions.dropna(subset=["reevaluated"]).set_index(["run", "stem"]).reevaluated
    )
    assert means.reindex(scored.index).to_numpy() == pytest.approx(scored.to_numpy())
