"""Tests for scripts/policy_finder/campaign.py, with new_instance.sh and pipeline.py faked."""

import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "policy_finder/campaign.py"
SPEC = importlib.util.spec_from_file_location("campaign", SCRIPT)
cm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cm)


class Fake:
    """Plays new_instance.sh and pipeline.py: writes the instance file and state.

    `outcomes[stem]` is a list of what each run of that version ends in:
    ("scored", pool), ("failed",), ("error",) or ("crash",) (writes nothing).
    """

    def __init__(self, wt_root, outcomes, default_pool=None):
        self.wt_root, self.outcomes, self.default_pool = wt_root, outcomes, default_pool
        self.commands = []

    def __call__(self, args, out):
        args = [str(a) for a in args]
        self.commands.append(args)
        pipeline = len(args) > 1 and args[1].endswith("pipeline.py")
        if pipeline:
            name = args[3]
        elif "--iterate-on" in args:
            name = args[args.index("--iterate-on") + 1]
        else:
            name = args[1]
        conf_path = self.wt_root / name / ".claude/policy_finder.json"
        if not pipeline:
            version = json.loads(conf_path.read_text())["version"] + 1 if conf_path.exists() else 1
            conf_path.parent.mkdir(parents=True, exist_ok=True)
            stem = cm.stem_of(name, version)
            conf_path.write_text(json.dumps({"name": name, "version": version, "rule_name": stem}))
        stem = json.loads(conf_path.read_text())["rule_name"]
        queue = self.outcomes.get(stem) or [("scored", self.default_pool(stem))]
        outcome = queue.pop(0) if len(queue) > 1 else queue[0]
        if outcome[0] == "crash":
            return 1
        state_path = self.wt_root / f"{stem}.state.json"
        state = {"status": outcome[0], "done": ["export", "agent"], "data": {
            "agent_runs": [{"result": {"total_cost_usd": 2.0}}]}}
        if outcome[0] == "scored":
            state["data"]["score"] = {"pool": outcome[1], "pool_se": 1.0,
                                      "best_of_n": outcome[1] + 1, "best_of_n_se": 1.0,
                                      "n_points": 6}
        if outcome[0] == "error":
            state["error"] = f"network {len(self.commands)}"
        state_path.write_text(json.dumps(state))
        return 0 if outcome[0] == "scored" else 1


@pytest.fixture(autouse=True)
def no_job_settings(monkeypatch):
    """No effort or tool budget from the job's environment."""
    for var in ("PF_REASONING_EFFORT", "PF_MODEL_EFFORTS", "PF_TOOL_BUDGET",
                "PF_TOOL_WARN"):
        monkeypatch.delenv(var, raising=False)


def make(tmp_path, monkeypatch, outcomes=None, pools=None, **settings):
    """A zero-shot campaign of 4 lineages, unless `settings` say otherwise."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "test-campaign.yml"
    path.write_text(json.dumps({"prefix": "pf-20990101", "n_fresh": 4, "generations": 0,
                                "parallel": 3, "retry_wait": 0, "model": "m/m",
                                "base_url": "http://x", **settings}))
    campaign = cm.Campaign(path, pf_runs=tmp_path / "runs")
    pools = pools or {}
    fake = Fake(campaign.wt_root, outcomes or {},
                default_pool=lambda stem: pools.get(stem, 60.0))
    monkeypatch.setattr(campaign, "execute", fake)
    monkeypatch.setattr(cm.time, "sleep", lambda s: None)
    return campaign, fake


def stems(campaign):
    return [[cm.stem_of(m["name"], m["version"]) for m in g["members"]]
            for g in campaign.state["generations"]]


def test_a_zero_shot_campaign_runs_every_lineage_once(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch, pools={"pf-20990101-3": 72})
    campaign.run()
    assert stems(campaign) == [[f"pf-20990101-{i}" for i in range(1, 5)]]
    assert campaign.state["generations"][0].get("finished")
    fresh = [c for c in fake.commands if c[1:2] == ["pf-20990101-1"]][0]
    # the model reaches new_instance.sh; later versions keep it
    assert fresh[2:] == ["--sobol-points", "256", "--model", "m/m", "--base-url", "http://x"]
    summary = (campaign.dir / "test-campaign.summary.md").read_text()
    assert "| 1 | pf-20990101-1 | scored | 60.00 ± 1.00 | 61.00 ± 1.00 |" in summary
    assert summary.index("| pf-20990101-3 | 72.00 |") < summary.index("| pf-20990101-1 | 60.00 |")


def test_errors_are_resumed_then_stop_the_campaign(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch,
                          outcomes={"pf-20990101-2": [("error",), ("error",), ("scored", 61)]})
    campaign.run()
    resumes = [c for c in fake.commands if c[1].endswith("pipeline.py") and c[3] == "pf-20990101-2"]
    assert len(resumes) == 2

    campaign, fake = make(tmp_path / "b", monkeypatch, error_retries=1,
                          outcomes={"pf-20990101-3": [("error",)]})
    with pytest.raises(cm.CampaignError, match="pf-20990101-3: error after 1"):
        campaign.run()
    # the other members finished, and the generation is not marked finished
    assert len([r for r in campaign.rows() if r["status"] == "scored"]) == 3
    assert "finished" not in campaign.state["generations"][0]


def test_resume_after_a_kill(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch,
                          outcomes={"pf-20990101-4": [("crash",)]})
    with pytest.raises(cm.CampaignError, match="start failed"):
        campaign.run()
    # a new driver on the same state: finished versions are not run again
    campaign2, fake2 = make(tmp_path, monkeypatch)
    assert stems(campaign2) == stems(campaign)
    campaign2.run()
    # only the crashed lineage runs again, and its instance exists: the pipeline
    assert len(fake2.commands) == 1
    first = fake2.commands[0]
    assert first[1].endswith("pipeline.py") and first[3] == "pf-20990101-4"
    assert campaign2.state["generations"][0].get("finished")


def test_a_running_version_resumes_with_the_pipeline(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch)
    wt = campaign.wt_root / "pf-20990101-1"
    (wt / ".claude").mkdir(parents=True)
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps({"version": 1, "rule_name": "pf-20990101-1"}))
    (campaign.wt_root / "pf-20990101-1.state.json").write_text(
        json.dumps({"status": "running", "done": ["export"], "data": {}}))
    campaign.run()
    assert [c for c in fake.commands if "pf-20990101-1" in c][0][1].endswith("pipeline.py")


@pytest.mark.parametrize("settings, match", [
    ({"model": None}, "needs model"),
    ({"base_url": None}, "needs base_url"),
    ({"harness": "claude"}, "harness is opencode"),
    ({"generations": 2}, "zero-shot only"),
    ({"mode": "multi"}, "mode is free or single_idea"),
    ({"setting": "exp2_diff"}, "there are prompts for settings"),
    ({"min_params": 1}, "min_params is 0"),
    ({"top_k": 4}, "no longer a setting"),
    ({"summarize": "x"}, "no longer a setting"),
    ({"scheduling": "lineages"}, "no longer a setting"),
    ({"prefix": "PF-x"}, "is not"),
])
def test_settings_are_validated(tmp_path, monkeypatch, settings, match):
    with pytest.raises(cm.CampaignError, match=match):
        make(tmp_path, monkeypatch, **settings)


def test_the_fixed_settings_may_be_stated(tmp_path, monkeypatch):
    campaign, _ = make(tmp_path, monkeypatch, harness="opencode", min_params=0,
                       max_params=5, iterate_max_params=5)
    assert "--harness" not in [str(a) for a in campaign.start_command("pf-20990101-1", 1)]


def test_a_summary_shows_tokens_and_catalogue_cost(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch)
    campaign.state["generations"] = [{"index": 1, "members": [
        {"name": "pf-20990101-1", "version": 1}]}]
    fake(["new_instance.sh", "pf-20990101-1"], None)
    state_path = campaign.wt_root / "pf-20990101-1.state.json"
    state = json.loads(state_path.read_text())
    state["data"]["agent_runs"] = [{"result": {"cost_catalog_usd": 0.15, "tokens": {
        "input": 290000, "cache_read": 1500000, "output": 13000}}}]
    state_path.write_text(json.dumps(state))
    text = campaign.write_summary()
    assert "OpenCode catalogue $" in text and "0.15, 290 / 1500 / 13" in text
    assert "needed more than one attempt: 0 of 1 with an agent" in text


def test_prefix_and_model_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_MODEL_TAG", "dsv41")
    monkeypatch.setenv("PF_LLM_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
    campaign, fake = make(tmp_path, monkeypatch, prefix="pfsi-exp2-{env:PF_MODEL_TAG}",
                          model="{env:PF_LLM_MODEL}", base_url="{env:PF_LLM_BASE_URL}",
                          mode="single_idea", generations=2)
    assert campaign.lineages()[0] == "pfsi-exp2-dsv41-1"
    command = [str(a) for a in campaign.start_command("pfsi-exp2-dsv41-1", 1)]
    assert "deepseek-ai/DeepSeek-V4.1-Flash-1017" in command
    # base_url stays for OpenCode to read from the agent's environment
    assert campaign.settings["base_url"] == "{env:PF_LLM_BASE_URL}"
    monkeypatch.delenv("PF_MODEL_TAG")
    with pytest.raises(cm.CampaignError, match="PF_MODEL_TAG"):
        make(tmp_path / "b", monkeypatch, prefix="pfsi-{env:PF_MODEL_TAG}")


def test_every_campaign_file_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_MODEL_TAG", "glm-5-3")
    monkeypatch.setenv("PF_LLM_MODEL", "zai-org/GLM-5.3")
    files = sorted((Path(cm.__file__).parent / "campaigns").glob("*.yml"))
    assert files
    for path in files:
        cm.Campaign(path, pf_runs=tmp_path)


def test_a_campaign_runs_at_one_reasoning_effort(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_REASONING_EFFORT", "high")
    campaign, _ = make(tmp_path, monkeypatch, reasoning_effort="high")
    campaign.run()
    assert campaign.state["reasoning_effort"] == "high"  # recorded in its state
    monkeypatch.setenv("PF_REASONING_EFFORT", "max")
    with pytest.raises(cm.CampaignError, match="reasoning_effort high"):
        make(tmp_path, monkeypatch, reasoning_effort="high")[0].run()  # the file's
    with pytest.raises(cm.CampaignError, match="its state ran at reasoning effort high"):
        make(tmp_path, monkeypatch)[0].run()  # a resume at another effort


def test_a_campaign_runs_at_one_tool_budget(tmp_path, monkeypatch):
    campaign, _ = make(tmp_path, monkeypatch)
    campaign.run()
    assert campaign.state["tool_budget"] == 100  # the default, recorded
    assert "tool budget 100" in (campaign.dir / "test-campaign.summary.md").read_text()
    assert campaign.state["tool_warn"] == 10
    monkeypatch.setenv("PF_TOOL_BUDGET", "50")
    with pytest.raises(cm.CampaignError, match="tool_budget 100"):
        make(tmp_path, monkeypatch)[0].run()
    monkeypatch.delenv("PF_TOOL_BUDGET")
    monkeypatch.setenv("PF_TOOL_WARN", "5")
    with pytest.raises(cm.CampaignError, match="tool_warn 10"):
        make(tmp_path, monkeypatch)[0].run()


def test_a_state_of_another_prefix_or_without_an_effort_is_refused(tmp_path, monkeypatch):
    campaign, _ = make(tmp_path, monkeypatch)
    campaign.state = {"generations": [{"index": 1, "members": [
        {"name": "pf-20990101-1", "version": 1}]}]}  # started before efforts
    monkeypatch.setenv("PF_REASONING_EFFORT", "high")
    with pytest.raises(cm.CampaignError, match="without a recorded reasoning effort"):
        campaign.check_effort()
    monkeypatch.delenv("PF_REASONING_EFFORT")
    campaign.check_effort()  # a model without an effort resumes it
    campaign.state["generations"][0]["members"][0]["name"] = "pf-other-1"
    with pytest.raises(cm.CampaignError, match="another prefix"):
        campaign.check_effort()


# -- single-idea mode: each lineage on its own ----------------------------------

def chains(tmp_path, monkeypatch, slow=None, outcomes=None, pools=None):
    """4 single-idea lineages, 3 versions after the first; `slow`: the
    lineage whose versions take longer (make() stubs time.sleep)."""
    campaign, fake = make(tmp_path, monkeypatch, outcomes=outcomes, pools=pools, n_fresh=4,
                          generations=3, parallel=4, mode="single_idea")
    run = fake.__call__
    starts = []

    def execute(args, out):
        stem = Path(out).name.replace(".campaign.out", "")
        starts.append(stem)
        if slow and (stem.startswith(slow + "-v") or stem == slow):
            threading.Event().wait(0.3)
        return run(args, out)
    monkeypatch.setattr(campaign, "execute", execute)
    return campaign, fake, starts


def test_lineages_do_not_wait_for_each_other(tmp_path, monkeypatch):
    campaign, _, starts = chains(tmp_path, monkeypatch, slow="pf-20990101-1")
    campaign.run()
    # the fast lineages finished all 4 versions before the slow one's second
    assert starts.index("pf-20990101-2-v4") < starts.index("pf-20990101-1-v2")
    assert all(g.get("finished") for g in campaign.state["generations"])
    assert [sorted(g) for g in stems(campaign)][3] == sorted(
        f"pf-20990101-{i}-v4" for i in range(1, 5))


def test_a_failed_change_leaves_the_chain_on_its_best_version(tmp_path, monkeypatch):
    # version 2 fails for good (its attempts used up): the chain goes on, the
    # next version built with --after-failure (new_instance.sh then takes the
    # best earlier version with a final run: instance_settings.base_version)
    campaign, fake, _ = chains(tmp_path, monkeypatch,
                               outcomes={"pf-20990101-1-v2": [("failed",)]})
    campaign.run()
    iterate = [c for c in fake.commands if c[1:3] == ["--iterate-on", "pf-20990101-1"]]
    assert len(iterate) == 3
    assert "--after-failure" not in iterate[0] and "--after-failure" in iterate[1]
    rows = {r["stem"]: r for r in campaign.rows()}
    assert rows["pf-20990101-1-v2"]["status"] == "failed"
    assert rows["pf-20990101-1-v2"]["failed_step"] == "collect"
    assert rows["pf-20990101-1-v4"]["status"] == "scored"
    sys.path.insert(0, str(SCRIPT.parent))
    import instance_settings

    wt = tmp_path / "wt"
    final = "plots/simulation/policy_finder/{}_sweep/final/sweep.json"
    for stem, pool in (("pf-20990101-1", 50.0), ("pf-20990101-1-v3", 49.0)):
        path = wt / final.format(stem)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"best_name": "p", "points": [{"name": "p",
                                                                   "pool": pool}]}))
    # v2 failed (no final): v4 is built on the seed, the best with a final
    assert instance_settings.base_version(str(wt), "pf-20990101-1", 4) == "pf-20990101-1"


def test_a_resume_continues_each_lineage_where_it_was(tmp_path, monkeypatch):
    # lineage 3's second version fails to start: the campaign stops with the
    # lineages at different versions
    outcomes = {"pf-20990101-3-v2": [("crash",), ("scored", 61.0)]}
    campaign, fake, _ = chains(tmp_path, monkeypatch, outcomes=outcomes)
    with pytest.raises(cm.CampaignError, match="pf-20990101-3-v2: start failed"):
        campaign.run()
    campaign, fake, starts = chains(tmp_path, monkeypatch, outcomes=outcomes)
    campaign.run()
    assert all(g.get("finished") for g in campaign.state["generations"])
    assert len(campaign.state["generations"]) == 4
    # every version started once in all (the crashed one twice)
    ran = [c[1:] for c in fake.commands]
    assert sum(1 for s in starts if s == "pf-20990101-3-v2") == 1
    assert len(ran) == len(starts)


def test_the_rerun_files_are_sized_by_the_submission(tmp_path, monkeypatch):
    campaigns = Path(__file__).resolve().parents[1] / "policy_finder/campaigns"
    real = campaigns / "dais-one-change-exp1.yml"
    monkeypatch.setenv("PF_MODEL_TAG", "glm-5-3")
    monkeypatch.setenv("PF_LLM_MODEL", "zai-org/GLM-5.3")
    for var in ("PF_CHAINS", "PF_CHANGES", "PF_SIZE_TAG", "PF_RUN_TAG"):
        monkeypatch.delenv(var, raising=False)
    c = cm.Campaign(real, pf_runs=tmp_path / "a")
    s = c.settings
    assert (s["prefix"], s["n_fresh"], s["parallel"], s["generations"]) == (
        "pfoc-exp1-glm-5-3", 20, 20, 20)  # the default: 20 x 20
    assert (s["mode"], s["reasoning_effort"], s["sobol_points"]) == ("single_idea", "high", 256)
    zero = cm.Campaign(campaigns / "dais-zero-shot-exp2.yml", pf_runs=tmp_path / "z").settings
    assert (zero["prefix"], zero["mode"], zero["n_fresh"], zero["generations"],
            zero["reasoning_effort"]) == ("pfzs-exp2-glm-5-3", "free", 20, 0, "high")
    monkeypatch.setenv("PF_CHAINS", "10")
    monkeypatch.setenv("PF_CHANGES", "10")
    monkeypatch.setenv("PF_SIZE_TAG", "-c10x10")  # campaign.slurm.sh's
    c = cm.Campaign(real, pf_runs=tmp_path / "b")
    s = c.settings
    assert (s["prefix"], s["n_fresh"], s["parallel"], s["generations"]) == (
        "pfoc-exp1-glm-5-3-c10x10", 10, 10, 10)
    monkeypatch.setenv("PF_RUN_TAG", "-r2")  # campaign.slurm.sh's, from RUN_TAG=r2
    assert cm.Campaign(real, pf_runs=tmp_path / "r").settings["prefix"] == (
        "pfoc-exp1-glm-5-3-c10x10-r2")
    monkeypatch.delenv("PF_RUN_TAG")
    monkeypatch.setenv("PF_CHAINS", "ten")
    with pytest.raises(cm.CampaignError, match="not a whole number"):
        cm.Campaign(real, pf_runs=tmp_path / "c")


def test_a_started_campaign_keeps_its_size(tmp_path, monkeypatch):
    campaign, _ = make(tmp_path, monkeypatch, mode="single_idea", generations=1)
    campaign.run()
    assert campaign.state["size"] == {"lineages": 4, "generations": 1}
    with pytest.raises(cm.CampaignError, match="ran with 4 lineages and 1 generations"):
        make(tmp_path, monkeypatch, mode="single_idea", generations=3)[0].run()


def test_the_single_idea_files_require_high_on_a_model_with_efforts(tmp_path, monkeypatch):
    real = Path(__file__).resolve().parents[1] / "policy_finder/campaigns/dais-one-change-exp2.yml"
    monkeypatch.setenv("PF_MODEL_TAG", "m")
    monkeypatch.setenv("PF_LLM_MODEL", "m/m")
    # a model with efforts whose job forgot REASONING_EFFORT: refused
    monkeypatch.setenv("PF_MODEL_EFFORTS", "low=Low high=High max=Max")
    monkeypatch.setenv("PF_REASONING_EFFORT", "max")
    with pytest.raises(cm.CampaignError, match="reasoning_effort high"):
        cm.Campaign(real, pf_runs=tmp_path / "a").check_effort()
    monkeypatch.setenv("PF_REASONING_EFFORT", "high")
    cm.Campaign(real, pf_runs=tmp_path / "b").check_effort()
    # a model without efforts runs the same file
    monkeypatch.setenv("PF_MODEL_EFFORTS", "")
    monkeypatch.setenv("PF_REASONING_EFFORT", "")
    c = cm.Campaign(real, pf_runs=tmp_path / "c")
    c.check_effort()
    assert c.state["reasoning_effort"] is None
