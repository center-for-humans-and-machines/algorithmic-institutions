def test_campaign_rl_and_proprietary_references(frames):
    references = frames["references"].set_index("reference")
    assert references.loc["rl_deployed", "score"] == 640
    assert not references.loc["rl_deployed", "common_seeds"]
    proprietary = references.loc["proprietary"].set_index("experiment")
    assert (
        proprietary.loc["exp2", "stem"] == "pf-a-v2"
        and proprietary.loc["exp1", "score"] == 630
    )
