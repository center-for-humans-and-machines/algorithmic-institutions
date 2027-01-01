def test_best_rule_so_far_and_kept(frames):
    chains = frames["chains"]
    one = chains[chains.lineage.str.endswith("exp2-x-1")].set_index("changes")
    assert one.best_reevaluated.tolist() == [60, 61, 61, 63]
    assert one.kept.tolist() == [True, True, False, True]
    assert set(chains.model) == {"deepseek_v4_1", "glm_5_3", "mistral_5_flash"}
