"""The stated facts of the selected rules hold when the rules are played."""

import pytest
import torch as th
from aimanager.manager.rule import load_rule, rule_inputs, run_rule

from shared import dag
from shared.paths import REPO_ROOT
from shared.testing import assert_committed_stats_reproduced
from strands.search.preprocess.rules.preprocess import build
from strands.search.units.selected_rules.unit import compute

NODE = dag.load()["search/units/selected_rules"]
RULES = dag.load()["search/generate/winning_rules"]
FOLDER = REPO_ROOT / "configs/managers/rule_based"


@pytest.fixture(scope="module")
def stats():
    rules = build({"winning_rules": FOLDER}, RULES.spec["params"])
    return compute({"rules": rules}, NODE.spec["params"])


def play(experiment, stem, c, groups=None, valid=None):
    """The rule's raw punishment of each player [A] for history c [A, t+1]."""
    code, params = load_rule(
        FOLDER / f"{stem}.yml", str(FOLDER / f"params/{stem}_best.json"), experiment
    )
    c = th.tensor(c, dtype=th.float).unsqueeze(0)
    valid = th.ones_like(c, dtype=th.bool) if valid is None else valid
    groups = th.zeros_like(c, dtype=th.long) if groups is None else groups
    p = th.zeros(c.shape[:-1] + (c.shape[-1] - 1,))
    return run_rule(code, params, rule_inputs(c, valid, p, groups, 0, experiment))[0]


def test_two_groups_rule_punishes_as_stated(stats):
    s = stats["exp2"]
    does, stem = s["does"], s["stem"]
    assert does["truce_rounds"] == [3, 7, 11, 15, 19, 23]
    assert does["dose_gone_from"] == 13
    generator = th.Generator().manual_seed(0)
    for t in range(stats["rounds"]):
        c = th.randint(5, 21, (8, t + 1), generator=generator).float()
        c[0, -1] = 0  # player 0 falls short in round t
        groups = th.tensor([0] * 4 + [1] * 4)[:, None].expand(8, t + 1)
        raw = play("exp2", stem, c.tolist(), groups.unsqueeze(0))
        m = c[:4, -4:].mean().item()
        target = (1 - does["target"]["pull"]) * m + does["target"]["pull"] * 9
        assert raw[0].item() == pytest.approx(does["rate"][t] * target, rel=1e-5)
        if t in does["truce_rounds"]:
            assert (raw == 0).all()
        if t >= does["dose_gone_from"]:
            assert does["rate"][t] in (0, pytest.approx(does["late_rate"]))
    assert does["target"]["at_group_mean"]["10"] == pytest.approx(9.70, abs=0.005)


def test_target_reads_the_last_four_rounds_of_the_own_group(stats):
    stem = stats["exp2"]["stem"]
    c = [[20] * 6 + [0]] + [[0] * 3 + [10] * 4] * 3 + [[20] * 7] * 4
    raw = play("exp2", stem, c, th.tensor([[0] * 7] * 4 + [[1] * 7] * 4)[None])
    s = stats["exp2"]["does"]
    m = (3 * 20 + 0 + 3 * 4 * 10) / 16
    target = (1 - s["target"]["pull"]) * m + s["target"]["pull"] * 9
    assert raw[0].item() == pytest.approx(s["rate"][6] * target, rel=1e-5)


def test_one_group_rule_punishes_as_stated(stats):
    s = stats["exp1"]
    does = s["does"]
    assert does["punishing_rounds"] == [0, 10]
    for t, row in does["punishment"].items():
        for c, expected in row.items():
            history = [[20] * int(t) + [int(c)]] + [[20] * (int(t) + 1)] * 3
            raw = play("exp1", s["stem"], history)
            assert int(raw[0].clamp(0, stats["cap"]).item()) == expected
    assert does["punishment"]["0"]["0"] == 30 and does["punishment"]["11"]["0"] == 0
    assert does["punishment"]["8"]["17"] == 0 and does["punishment"]["0"]["16"] == 1


def test_committed_stats_are_reproduced():
    assert_committed_stats_reproduced("search/units/selected_rules")
