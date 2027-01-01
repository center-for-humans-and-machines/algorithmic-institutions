def test_majority_sets_unfold_into_one_row_per_feature(frames):
    labels = frames["labels"]
    rule = labels[(labels["item"] == "rule") & labels.named]
    one = rule[rule.stem.str.endswith("exp2-x-1-v3")].feature.tolist()
    assert one == ["fixed standard", "round dependence"]
    # zero-shot rules have no change item
    assert not ((labels["mode"] == "zero_shot") & (labels["item"] == "change")).any()
