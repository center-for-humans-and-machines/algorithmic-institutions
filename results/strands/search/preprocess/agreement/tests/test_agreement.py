def test_every_measure_is_a_row(frames):
    agreement = frames["agreement"].set_index(["measure", "item", "feature", "raters"])
    assert agreement.loc[("pooled_fleiss", "rule", "all", "all"), "kappa"] == 0.7
    assert agreement.loc[("pair", "change", "flat amount", "a / c"), "kappa"] == 0.6
    assert agreement.loc[("consistency", "change", "all", "all"), "agreement"] == 0.75
