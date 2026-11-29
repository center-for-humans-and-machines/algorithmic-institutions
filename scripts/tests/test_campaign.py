"""Tests for scripts/policy_finder/campaign.py, with new_instance.sh and pipeline.py faked."""

import importlib.util
import json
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


def make(tmp_path, monkeypatch, outcomes=None, pools=None, **settings):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "test-campaign.yml"
    path.write_text(json.dumps({"prefix": "pf-20990101", "n_fresh": 4, "generations": 2,
                                "top_k": 2, "parallel": 3, "retry_wait": 0, **settings}))
    campaign = cm.Campaign(path, pf_runs=tmp_path / "runs")
    pools = pools or {}
    fake = Fake(campaign.wt_root, outcomes or {},
                default_pool=lambda stem: pools.get(stem, 60.0))
    monkeypatch.setattr(campaign, "execute", fake)
    monkeypatch.setattr(campaign, "cluster_up", lambda: True)
    monkeypatch.setattr(cm.time, "sleep", lambda s: None)
    return campaign, fake


def stems(campaign):
    return [[cm.stem_of(m["name"], m["version"]) for m in g["members"]]
            for g in campaign.state["generations"]]


def test_selection_iterates_the_best_lineages(tmp_path, monkeypatch):
    pools = {"pf-20990101-1": 50, "pf-20990101-2": 70, "pf-20990101-3": 65,
             "pf-20990101-4": 55, "pf-20990101-2-v2": 60, "pf-20990101-3-v2": 72}
    campaign, fake = make(tmp_path, monkeypatch, pools=pools)
    campaign.run()
    assert stems(campaign) == [
        ["pf-20990101-1", "pf-20990101-2", "pf-20990101-3", "pf-20990101-4"],
        ["pf-20990101-2-v2", "pf-20990101-3-v2"],
        # lineage bests: 3 -> 72, 2 -> 70 (its v2 at 60 does not lower it)
        ["pf-20990101-3-v3", "pf-20990101-2-v3"],
    ]
    fresh = [c for c in fake.commands if c[1:2] == ["pf-20990101-1"]][0]
    assert fresh[2:] == ["--min-params", "1", "--max-params", "5", "--sobol-points", "256"]
    assert ["--iterate-on", "pf-20990101-2"] in [c[1:3] for c in fake.commands[4:6]]
    summary = (campaign.dir / "test-campaign.summary.md").read_text()
    assert "| 3 | pf-20990101-3-v3 | scored | 60.00 ± 1.00 | 61.00 ± 1.00 | 2.0 |" in summary


def test_a_failed_version_keeps_its_slot(tmp_path, monkeypatch):
    pools = {"pf-20990101-1": 70, "pf-20990101-2": 65, "pf-20990101-3": 50, "pf-20990101-4": 50}
    campaign, fake = make(tmp_path, monkeypatch, pools=pools,
                          outcomes={"pf-20990101-1-v2": [("failed",)]})
    campaign.run()
    assert stems(campaign)[2] == ["pf-20990101-1-v3", "pf-20990101-2-v3"]
    iterate = [c for c in fake.commands if c[1:3] == ["--iterate-on", "pf-20990101-1"]]
    assert "--after-failure" not in iterate[0] and "--after-failure" in iterate[1]
    rows = {r["stem"]: r for r in campaign.rows()}
    assert rows["pf-20990101-1-v2"]["failed_step"] == "collect"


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


def test_errors_while_raven_is_down_are_not_counted(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch, error_retries=1, outcomes={
        "pf-20990101-2": [("error",), ("error",), ("error",), ("scored", 61)]})
    answers = iter([True, False, False, True, False, True])  # Raven down twice
    monkeypatch.setattr(campaign, "cluster_up", lambda: next(answers, True))
    campaign.run()
    log = campaign.log_path.read_text()
    assert "pf-20990101-2: Raven does not answer, waiting for it" in log
    assert log.count("pf-20990101-2: error while Raven was down, resuming") == 2
    assert "pf-20990101-2: error, resuming (1/1)" in log


def test_resume_after_a_kill(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch,
                          outcomes={"pf-20990101-4": [("crash",)]})
    with pytest.raises(cm.CampaignError, match="start failed"):
        campaign.run()
    # a new driver on the same state: finished versions are not run again
    campaign2, fake2 = make(tmp_path, monkeypatch)
    assert stems(campaign2)[0] == stems(campaign)[0]
    campaign2.run()
    # only the crashed lineage runs again, and its instance exists: the pipeline
    first = fake2.commands[0]
    assert first[1].endswith("pipeline.py") and first[3] == "pf-20990101-4"
    reruns = [c for c in fake2.commands if "--iterate-on" not in c
              and c[-1] in campaign2.lineages()[:3]]
    assert not reruns
    assert len(campaign2.state["generations"]) == 3


def test_a_running_version_resumes_with_the_pipeline(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch, generations=0)
    wt = campaign.wt_root / "pf-20990101-1"
    (wt / ".claude").mkdir(parents=True)
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps({"version": 1, "rule_name": "pf-20990101-1"}))
    (campaign.wt_root / "pf-20990101-1.state.json").write_text(
        json.dumps({"status": "running", "done": ["export"], "data": {}}))
    campaign.run()
    assert [c for c in fake.commands if "pf-20990101-1" in c][0][1].endswith("pipeline.py")


def test_a_version_run_ahead_is_adopted(tmp_path, monkeypatch):
    pools = {"pf-20990101-1": 70, "pf-20990101-2": 65, "pf-20990101-3": 50, "pf-20990101-4": 50}
    campaign, fake = make(tmp_path, monkeypatch, pools=pools, generations=1)
    campaign.members(0)
    for m in campaign.state["generations"][0]["members"]:
        campaign.run_version(m["name"], m["version"])
    # lineages 1 and 3 got a version 2 outside any generation
    for name in ("pf-20990101-1", "pf-20990101-3"):
        campaign.run_version(name, 2)
    assert {m["name"]: m["version"] for m in campaign.members(1)} == {
        "pf-20990101-1": 2, "pf-20990101-2": 2}
    campaign.run()
    rows = {r["stem"] for r in campaign.rows()}
    assert "pf-20990101-3-v2" not in rows  # never selected: an extra, outside the campaign


def test_harness_opencode_reaches_new_instance(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch, harness="opencode",
                          model="qwen/qwen3-coder-next", providers=["parasail/bf16"])
    command = [str(a) for a in campaign.start_command("pf-20990101-1", 1)]
    i = command.index("--harness")
    assert command[i:i + 6] == ["--harness", "opencode", "--model", "qwen/qwen3-coder-next",
                                "--providers", "parasail/bf16"]
    # the default campaign passes no harness
    plain, _ = make(tmp_path / "plain", monkeypatch)
    assert "--harness" not in [str(a) for a in plain.start_command("pf-20990101-1", 1)]



@pytest.mark.parametrize("settings, match", [
    ({"harness": "opencode"}, "needs model"),
    ({"harness": "opencode", "model": "q/c", "providers": "parasail/bf16"}, "list"),
    ({"harness": "claude", "model": "q/c"}, "for harness opencode"),
    ({"harness": "codex"}, "claude or opencode"),
    ({"harness": "opencode", "model": "q/c", "openrouter_max_usage": "21"}, "number"),
])
def test_harness_settings_are_validated(tmp_path, monkeypatch, settings, match):
    with pytest.raises(cm.CampaignError, match=match):
        make(tmp_path, monkeypatch, **settings)


def test_a_budget_stop_ends_the_campaign(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch,
                          outcomes={"pf-20990101-1": [("stopped",)]},
                          harness="opencode", model="q/c", openrouter_max_usage=21.3)
    assert campaign.env()["PF_OPENROUTER_MAX_USAGE"] == "21.3"
    with pytest.raises(cm.CampaignError, match="stopped"):
        campaign.run_version("pf-20990101-1", 1)
    # the next `campaign run` resumes it (here: the budget was raised)
    fake.outcomes["pf-20990101-1"] = [("scored", 61.0)]
    assert campaign.run_version("pf-20990101-1", 1) == "scored"
    assert fake.commands[-1][1].endswith("pipeline.py")


def test_an_opencode_summary_shows_tokens_and_catalogue_cost(tmp_path, monkeypatch):
    campaign, fake = make(tmp_path, monkeypatch, harness="opencode", model="q/c")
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


def test_prefix_and_model_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_MODEL_TAG", "dsv41")
    monkeypatch.setenv("PF_LLM_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
    campaign, fake = make(tmp_path, monkeypatch, prefix="pfsi-exp2-{env:PF_MODEL_TAG}",
                          harness="opencode", model="{env:PF_LLM_MODEL}",
                          base_url="{env:PF_LLM_BASE_URL}")
    assert campaign.lineages()[0] == "pfsi-exp2-dsv41-1"
    command = [str(a) for a in campaign.start_command("pfsi-exp2-dsv41-1", 1)]
    assert "deepseek-ai/DeepSeek-V4.1-Flash-1017" in command
    # base_url stays for OpenCode to read from the agent's environment
    assert campaign.settings["base_url"] == "{env:PF_LLM_BASE_URL}"
    monkeypatch.delenv("PF_MODEL_TAG")
    with pytest.raises(cm.CampaignError, match="PF_MODEL_TAG"):
        make(tmp_path / "b", monkeypatch, prefix="pfsi-{env:PF_MODEL_TAG}")


def test_every_campaign_file_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_MODEL_TAG", "qwen3-coder-next")
    monkeypatch.setenv("PF_LLM_MODEL", "Qwen/Qwen3-Coder-Next")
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


# -- scheduling lineages: no barrier without pruning ---------------------------

def unpruned(tmp_path, monkeypatch, scheduling, slow=None, outcomes=None, pools=None):
    """4 lineages, 3 generations after the first, no pruning; `slow`: the
    lineage whose versions take longer (make() stubs time.sleep)."""
    campaign, fake = make(tmp_path, monkeypatch, outcomes=outcomes, pools=pools, n_fresh=4,
                          top_k=4, generations=3, parallel=4, scheduling=scheduling)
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
    campaign, _, starts = unpruned(tmp_path, monkeypatch, "lineages", slow="pf-20990101-1")
    campaign.run()
    # the fast lineages finished all 4 versions before the slow one's second
    assert starts.index("pf-20990101-2-v4") < starts.index("pf-20990101-1-v2")
    assert campaign.state["scheduling"] == "lineages"
    assert all(g.get("finished") for g in campaign.state["generations"])
    assert "scheduling: lineages" in (campaign.dir / "test-campaign.summary.md").read_text()


def test_both_schedulings_run_the_same_versions(tmp_path, monkeypatch):
    pools = {"pf-20990101-2": 70, "pf-20990101-3-v2": 72, "pf-20990101-1-v3": 50}
    results = {}
    for scheduling in ("generations", "lineages"):
        campaign, _, _ = unpruned(tmp_path / scheduling, monkeypatch, scheduling,
                                  pools=pools)
        campaign.run()
        results[scheduling] = (
            [sorted(g) for g in stems(campaign)],
            {r["stem"]: (r["status"], r["pool"]) for r in campaign.rows()})
    assert results["generations"] == results["lineages"]
    assert results["lineages"][0][3] == sorted(f"pf-20990101-{i}-v4" for i in range(1, 5))


def test_a_resume_continues_each_lineage_where_it_was(tmp_path, monkeypatch):
    # lineage 3's second version fails to start: the campaign stops with the
    # lineages at different versions
    outcomes = {"pf-20990101-3-v2": [("crash",), ("scored", 61.0)]}
    campaign, fake, _ = unpruned(tmp_path, monkeypatch, "lineages", outcomes=outcomes)
    with pytest.raises(cm.CampaignError, match="pf-20990101-3-v2: start failed"):
        campaign.run()
    campaign, fake, starts = unpruned(tmp_path, monkeypatch, "lineages", outcomes=outcomes)
    campaign.run()
    assert all(g.get("finished") for g in campaign.state["generations"])
    assert len(campaign.state["generations"]) == 4
    # every version started once in all (the crashed one twice)
    ran = [c[1:] for c in fake.commands]
    assert sum(1 for s in starts if s == "pf-20990101-3-v2") == 1
    assert len(ran) == len(starts)


def test_scheduling_lineages_needs_no_pruning_and_stays(tmp_path, monkeypatch):
    with pytest.raises(cm.CampaignError, match="needs no pruning"):
        make(tmp_path / "a", monkeypatch, scheduling="lineages")  # top_k 2 < n_fresh 4
    campaign, _ = make(tmp_path / "b", monkeypatch)
    campaign.run()
    assert campaign.state["scheduling"] == "generations"
    with pytest.raises(cm.CampaignError, match="ran pruned generations"):
        make(tmp_path / "b", monkeypatch, top_k=4, scheduling="lineages")[0].run()


def test_a_resume_may_switch_to_lineages_and_add_the_rule(tmp_path, monkeypatch):
    # an unpruned campaign started under generations, cut after generation 2
    campaign, fake, _ = unpruned(tmp_path, monkeypatch, "generations")
    calls = []

    def cut():  # the job ends after generation 2
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
    campaign.summarize = cut
    with pytest.raises(KeyboardInterrupt):
        campaign.run()
    campaign, fake, _ = unpruned(tmp_path, monkeypatch, "lineages")
    campaign.settings["stop_when_finished"] = 1.0
    campaign.run()
    changes = [(c["setting"], c["from"], c["to"]) for c in campaign.state["setting_changes"]]
    assert changes == [("scheduling", "generations", "lineages"),
                       ("stop_when_finished", None, 1.0)]
    assert len(stems(campaign)) == 4 and all(len(g) == 4 for g in stems(campaign))
    assert all(len([c for c in fake.commands if c[1:2] == [f"pf-20990101-{i}"]]) == 0
               for i in range(1, 5))  # nothing of the first run ran again


def test_lineages_back_to_generations_only_at_one_version(tmp_path, monkeypatch):
    outcomes = {"pf-20990101-3-v2": [("crash",), ("scored", 61.0)]}
    # lineage 3 slow: the others are ahead when its second version crashes
    campaign, _, _ = unpruned(tmp_path, monkeypatch, "lineages", outcomes=outcomes,
                              slow="pf-20990101-3")
    with pytest.raises(cm.CampaignError):
        campaign.run()
    versions = {(campaign.conf(n) or {}).get("version") for n in campaign.lineages()}
    assert len(versions) > 1
    campaign, _, _ = unpruned(tmp_path, monkeypatch, "generations", outcomes=outcomes)
    with pytest.raises(cm.CampaignError, match="cannot resume under generations"):
        campaign.run()


# -- the tail rule (stop_when_finished) ------------------------------------------

def tailed(tmp_path, monkeypatch, slow=("pf-20990101-3", "pf-20990101-4"), wait=1.0,
           **settings):
    """4 lineages, 3 versions each, stop_when_finished 0.5; the `slow`
    lineages' versions sit in their agent step until the campaign's marker
    cuts them (as pipeline.py does: stopped_tail) or `wait` seconds pass."""
    settings = {"stop_when_finished": 0.5, **settings}
    campaign, fake = make(tmp_path, monkeypatch, n_fresh=4, top_k=4, generations=2,
                          parallel=4, scheduling="lineages", **settings)
    run = fake.__call__

    def execute(args, out):
        stem = Path(out).name.replace(".campaign.out", "")
        name = next((n for n in slow if stem == n or stem.startswith(n + "-v")), None)
        if name:
            version = 1 if stem == name else int(stem.rsplit("-v", 1)[1])
            conf = campaign.wt_root / name / ".claude/policy_finder.json"
            conf.parent.mkdir(parents=True, exist_ok=True)
            conf.write_text(json.dumps({"name": name, "version": version, "rule_name": stem}))
            state_path = campaign.wt_root / f"{stem}.state.json"
            state_path.write_text(json.dumps({"status": "running", "done": ["export"],
                                              "data": {}}))
            marker = campaign.wt_root / f"{stem}.tail_cut"
            for _ in range(int(wait / 0.05)):
                if marker.exists():
                    state_path.write_text(json.dumps({
                        "status": "stopped_tail", "done": ["export"],
                        "error": marker.read_text().strip(), "data": {}}))
                    return 1
                threading.Event().wait(0.05)
            # not cut: the fake pipeline runs the version from its start
            if version == 1:
                conf.unlink()
            else:
                conf.write_text(json.dumps({"name": name, "version": version - 1,
                                            "rule_name": cm.stem_of(name, version - 1)}))
        return run(args, out)
    monkeypatch.setattr(campaign, "execute", execute)
    return campaign, fake


def test_the_tail_rule_cuts_at_its_threshold(tmp_path, monkeypatch):
    campaign, _ = tailed(tmp_path, monkeypatch)
    campaign.run()
    tail = campaign.state["tail"]
    log = (campaign.dir / "test-campaign.log").read_text()
    # not before the second lineage finished every generation
    fired = log.index("tail rule:")
    assert log.index("pf-20990101-1-v3: scored") < fired
    assert log.index("pf-20990101-2-v3: scored") < fired
    assert tail["finished_lineages"] == ["pf-20990101-1", "pf-20990101-2"]
    assert tail["lineages"] == {
        "pf-20990101-1": {"completed": 3, "cut_at": None},
        "pf-20990101-2": {"completed": 3, "cut_at": None},
        "pf-20990101-3": {"completed": 0, "cut_at": 1},
        "pf-20990101-4": {"completed": 0, "cut_at": 1}}
    assert sorted(tail["not_started"]) == ["pf-20990101-3-v2", "pf-20990101-3-v3",
                                           "pf-20990101-4-v2", "pf-20990101-4-v3"]
    # the generations keep what ran, every one finished
    assert stems(campaign)[1] == ["pf-20990101-1-v2", "pf-20990101-2-v2"]
    assert all(g.get("finished") for g in campaign.state["generations"])
    statuses = {r["stem"]: r["status"] for r in campaign.rows()}
    assert statuses["pf-20990101-3"] == statuses["pf-20990101-4"] == "stopped_tail"
    assert "ended by the tail rule" in (campaign.dir / "test-campaign.summary.md").read_text()


def test_the_tail_rule_is_remembered_on_resume(tmp_path, monkeypatch):
    # a job killed after the rule fired, before it marked anything: the slow
    # lineages' first versions are still running in their agent step
    campaign, _ = tailed(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign, "stop_cut_agents", lambda total: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        campaign.run()
    for n in (3, 4):  # their pipelines died with the job
        (campaign.wt_root / f"pf-20990101-{n}.state.json").write_text(json.dumps(
            {"status": "running", "done": ["export"], "data": {}}))
    assert "tail" in json.loads(campaign.state_path.read_text())
    campaign, fake = tailed(tmp_path, monkeypatch)
    campaign.run()
    # the cut lineages resumed only into their cut, the finished ones not at all
    assert [c for c in fake.commands] == []
    assert campaign.state["tail"]["lineages"]["pf-20990101-3"]["cut_at"] == 1
    assert all(g.get("finished") for g in campaign.state["generations"])


def test_the_tail_rule_is_off_by_default_and_needs_lineages(tmp_path, monkeypatch):
    campaign, _ = tailed(tmp_path / "off", monkeypatch, stop_when_finished=None, wait=0.2)
    campaign.run()
    assert "tail" not in campaign.state
    assert len(stems(campaign)) == 3 and all(len(g) == 4 for g in stems(campaign))
    with pytest.raises(cm.CampaignError, match="needs scheduling lineages"):
        make(tmp_path / "gen", monkeypatch, stop_when_finished=0.75)


def test_a_fresh_campaign_refuses_leftover_tail_markers(tmp_path, monkeypatch):
    campaign, _ = tailed(tmp_path, monkeypatch)
    campaign.wt_root.mkdir(parents=True, exist_ok=True)
    (campaign.wt_root / "pf-20990101-2-v3.tail_cut").write_text("old\n")
    with pytest.raises(cm.CampaignError, match="leftover tail-rule markers"):
        campaign.run()


def test_the_single_idea_size_is_a_submissions(tmp_path, monkeypatch):
    real = Path(__file__).resolve().parents[1] / "policy_finder/campaigns/dais-single-exp1.yml"
    monkeypatch.setenv("PF_MODEL_TAG", "glm-5-3")
    monkeypatch.setenv("PF_LLM_MODEL", "zai-org/GLM-5.3")
    for var in ("PF_CHAINS", "PF_CHANGES", "PF_SIZE_TAG"):
        monkeypatch.delenv(var, raising=False)
    c = cm.Campaign(real, pf_runs=tmp_path / "a")
    s = c.settings
    assert (s["prefix"], s["n_fresh"], s["top_k"], s["parallel"], s["generations"]) == (
        "pfsi1-exp1-glm-5-3", 20, 20, 20, 20)  # the default: 20 x 20, as before
    monkeypatch.setenv("PF_CHAINS", "10")
    monkeypatch.setenv("PF_CHANGES", "10")
    monkeypatch.setenv("PF_SIZE_TAG", "-c10x10")  # campaign.slurm.sh's
    c = cm.Campaign(real, pf_runs=tmp_path / "b")
    s = c.settings
    assert (s["prefix"], s["n_fresh"], s["top_k"], s["parallel"], s["generations"]) == (
        "pfsi1-exp1-glm-5-3-c10x10", 10, 10, 10, 10)
    monkeypatch.setenv("PF_CHAINS", "ten")
    with pytest.raises(cm.CampaignError, match="not a whole number"):
        cm.Campaign(real, pf_runs=tmp_path / "c")


def test_a_started_campaign_keeps_its_size(tmp_path, monkeypatch):
    campaign, _ = make(tmp_path, monkeypatch, top_k=4, scheduling="lineages")
    campaign.run()
    assert campaign.state["size"] == {"lineages": 4, "generations": 2}
    with pytest.raises(cm.CampaignError, match="ran with 4 lineages and 2 generations"):
        make(tmp_path, monkeypatch, top_k=4, scheduling="lineages", generations=3)[0].run()


def test_the_single_idea_files_require_high_on_a_model_with_efforts(tmp_path, monkeypatch):
    real = Path(__file__).resolve().parents[1] / "policy_finder/campaigns/dais-single-exp2.yml"
    monkeypatch.setenv("PF_MODEL_TAG", "m")
    monkeypatch.setenv("PF_LLM_MODEL", "m/m")
    # a model with efforts whose job forgot REASONING_EFFORT: refused
    monkeypatch.setenv("PF_MODEL_EFFORTS", "low=Low high=High max=Max")
    monkeypatch.setenv("PF_REASONING_EFFORT", "max")
    with pytest.raises(cm.CampaignError, match="reasoning_effort high"):
        cm.Campaign(real, pf_runs=tmp_path / "a").check_effort()
    monkeypatch.setenv("PF_REASONING_EFFORT", "high")
    cm.Campaign(real, pf_runs=tmp_path / "b").check_effort()
    # Qwen3-Coder-Next has none: it runs the same file
    monkeypatch.setenv("PF_MODEL_EFFORTS", "")
    monkeypatch.setenv("PF_REASONING_EFFORT", "")
    c = cm.Campaign(real, pf_runs=tmp_path / "c")
    c.check_effort()
    assert c.state["reasoning_effort"] is None
