from shared import dag
from shared.paths import REPO_ROOT
from strands.search.preprocess.rules.preprocess import build


def test_the_selected_rules_parameters_are_read():
    params = dag.load()["search/preprocess/rules"].spec["params"]
    rules = build({"winning_rules": REPO_ROOT / "configs/managers/rule_based"}, params)
    two = rules[rules.experiment == "exp2"].set_index("param")
    assert list(two.index) == ["norm", "slope", "dose", "taper", "pull"]
    assert two.loc["norm", "value"] == 9 and two.loc["slope", "log"]
    assert (two.loc["pull", "low"], two.loc["pull", "high"]) == (0.05, 0.7)
    assert rules[rules.experiment == "exp1"].param.tolist()[0] == "threshold"
