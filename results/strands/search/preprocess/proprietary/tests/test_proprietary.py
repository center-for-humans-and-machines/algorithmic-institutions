def test_first_and_final_best_per_campaign(frames):
    proprietary = frames["proprietary"]
    assert proprietary.first_best.sum() == 2 and proprietary.final_best.sum() == 2
    first = proprietary[proprietary.first_best].set_index("experiment")
    assert (
        first.loc["exp2", "stem"] == "pf-a-1" and first.loc["exp2", "generation"] == 1
    )
