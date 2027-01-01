"""The policy finder's two winning rules (docs/handover/winning_rules.md): they
load with their params, match their re-evaluation sim configs, and punish as
described.

The rule-level tests need only torch (local); the manager test plays the rules
through RuleBasedManager, which imports PyG (Raven, or any machine with PyG;
skipped without torch_scatter).
"""

import json
from pathlib import Path

import pytest
import torch as th
import yaml

from aimanager.manager.rule import load_rule, rule_inputs, run_rule, validate_rule

ROOT = Path(__file__).resolve().parents[3]
RULES = ROOT / "configs/managers/rule_based"
SIMS = ROOT / "configs/simulation/manager_testing"
EXP2 = "pfoc-exp2-glm53-high-ext-1-v19"
EXP1 = "pfoc-exp1-glm53-high-ext-20-v20"
#: rule stem: (setting, its re-evaluation sim config)
WINNERS = {
    EXP2: ("exp2", "31_LEVIN_pfoc_exp2_winner_reeval.yml"),
    EXP1: ("exp1", "32_EXP1_pfoc_exp1_winner_reeval.yml"),
}


def _load(stem):
    rule, params = RULES / f"{stem}.yml", RULES / f"params/{stem}_best.json"
    return load_rule(rule, str(params), WINNERS[stem][0])


def _raw(stem, c, valid, groups, group=0):
    """The rule's raw punishment [A] of one episode with history [A, t+1]."""
    code, params = _load(stem)
    c = th.tensor(c, dtype=th.float).unsqueeze(0)
    valid = th.tensor(valid, dtype=th.bool).unsqueeze(0)
    groups = th.tensor(groups, dtype=th.long).unsqueeze(0)
    p = th.zeros(c.shape[:-1] + (c.shape[-1] - 1,))
    inputs = rule_inputs(c, valid, p, groups, group, WINNERS[stem][0])
    return run_rule(code, params, inputs)[0], params


@pytest.mark.parametrize("stem", WINNERS)
def test_params_match_the_sim_config(stem):
    _, params = _load(stem)
    config = yaml.safe_load((SIMS / WINNERS[stem][1]).read_text())
    (manager,) = [m for m in config["managers"].values() if m["type"] == "rule_based"]
    assert manager["rule"] == f"configs/managers/rule_based/{stem}.yml"
    assert manager["params"] == params
    assert manager.get("setting", "exp2") == WINNERS[stem][0]


@pytest.mark.parametrize("stem", WINNERS)
def test_validates(stem):
    # the final runs allowed 0 to 5 params (scripts/policy_finder/campaign.py)
    rule = RULES / f"{stem}.yml"
    assert validate_rule(rule, max_params=5, n_points=8, setting=WINNERS[stem][0])


def test_exp2_round_0_by_hand():
    """Round 0: target between the own group's valid mean and `norm`; the
    opening dose at full strength; a timed-out player is out of the mean."""
    c = [[4], [8], [12], [20], [0], [5], [10], [15]]
    valid = [[True], [False], [True], [True]] + [[True]] * 4
    raw, q = _raw(EXP2, c, valid, [[0]] * 4 + [[1]] * 4)
    m = (4 + 12 + 20) / 3
    target = (1 - q["pull"]) * m + q["pull"] * q["norm"]
    for i in range(4):
        short = max(target - c[i][0], 0)
        expected = q["slope"] * short + q["dose"] * short / 20
        assert raw[i].item() == pytest.approx(expected, rel=1e-5)
    assert raw[3].item() == 0  # above the target


def test_exp2_truce_and_taper():
    """No punishment in rounds 3, 7, ..., 23; the dose is gone from round
    `taper` (13) on, leaving `slope` per point of shortfall."""
    t = 14
    c = [[10] * (t + 1)] * 3 + [[0] * (t + 1)] + [[10] * (t + 1)] * 4
    groups = [[0] * (t + 1)] * 4 + [[1] * (t + 1)] * 4
    raw, q = _raw(EXP2, c, [[True] * (t + 1)] * 8, groups)
    m = (3 * 10 + 0) / 4
    target = (1 - q["pull"]) * m + q["pull"] * q["norm"]
    assert raw[3].item() == pytest.approx(q["slope"] * target, rel=1e-5)
    for t in (3, 7, 11, 15, 19, 23):
        h = [[0] * (t + 1)] * 8
        raw, _ = _raw(EXP2, h, [[True] * (t + 1)] * 8, [[0] * (t + 1)] * 8)
        assert raw.abs().max().item() == 0


def test_exp1_by_hand():
    """Full dose through round 7, tapering to round 10, none from round 11;
    the deep surcharge front-loaded; timed-out players are not punished."""
    _, q = _load(EXP1)
    c = [0, 5, 12, 18]
    for t, tp in ((0, 1.0), (7, 1.0), (9, 0.5), (11, 0.0), (23, 0.0)):
        h = [[x] * (t + 1) for x in c]
        raw, _ = _raw(EXP1, h, [[True] * (t + 1)] * 4, [[0] * (t + 1)] * 4)
        start = 24 - q["last_rounds"]
        fl = 1 + 0.75 * (max(start - t, 0) / start) ** 2
        on = 1.0 if t < start else 0.0
        for i, x in enumerate(c):
            short = max(q["threshold"] - x, 0)
            deep = max(q["deep_cut"] - x, 0) / q["deep_cut"]
            expected = on * (q["slope"] * tp * short + q["deep_boost"] * fl * deep**2)
            assert raw[i].item() == pytest.approx(expected, rel=1e-5, abs=1e-6)
    raw, _ = _raw(EXP1, [[0]] * 4, [[False], [True], [True], [True]], [[0]] * 4)
    assert raw[0].item() == 0 and raw[1].item() > 0


@pytest.mark.parametrize("stem", WINNERS)
def test_manager_plays_a_game(stem):
    """24 rounds through RuleBasedManager.batched_punish, as the sim plays it:
    integer punishments in 0..30, none where the rule rests."""
    pytest.importorskip("torch_scatter")
    from aimanager.manager.api_manager import RuleBasedManager

    setting = WINNERS[stem][0]
    rule = RULES / f"{stem}.yml"
    params = json.loads((RULES / f"params/{stem}_best.json").read_text())
    manager = RuleBasedManager(rule=str(rule), params=params, setting=setting)
    n = 8 if setting == "exp2" else 4
    g = th.Generator().manual_seed(0)
    groups = th.tensor([0, 0, 0, 0, 1, 1, 1, 1][:n]).view(1, n, 1)
    charged = th.zeros((1, n, 1), dtype=th.long)
    for t in range(24):
        valid = th.rand((1, n, 1), generator=g) > 0.1
        state = {
            "contribution": th.randint(0, 21, (1, n, 1), generator=g),
            "contribution_valid": valid,
            "prev_punishment": charged,
            "agent_group": groups if setting == "exp2" else th.zeros_like(groups),
            "round_number": th.full((1, n, 1), t),
            "punishment": th.zeros((1, n, 1), dtype=th.long),
        }
        got = manager.batched_punish(state)
        assert got.dtype == th.int64 and 0 <= got.min() and got.max() <= 30
        if (setting == "exp2" and t % 4 == 3) or (setting == "exp1" and t >= 11):
            assert got.max() == 0
        charged = th.where(valid, got, th.zeros_like(got))
