def test_one_row_per_version_with_the_campaign_status(frames):
    versions = frames["versions"]
    stopped = versions[versions.lineage.str.endswith("exp1-x-2")].set_index("changes")
    assert stopped.status.tolist() == ["scored", "scored", "failed", "cut", "not_run"]
    assert stopped.reevaluated.isna().tolist() == [False, False, True, True, True]
    assert versions.selected.sum() == 2 * 8  # one per campaign
    assert set(versions["round"]) == {"extended", "three_model"}
