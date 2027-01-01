def test_one_row_per_change_with_kind_and_operation(frames):
    changes = frames["changes"].set_index("stem")
    one = changes.loc["pfoc-exp2-glm53-glm53-ext-oc20x20-exp2-x-1-v3"]
    assert (one.change_kind, one.operation, one.base_version) == ("rated", "add", 2)
    assert len(changes) == 3 * 3 + 3 * 4  # no zero-shot rules
