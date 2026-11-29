"""Tests for infra/dais/campaign_check.py's verdict on failed versions."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "infra/dais/campaign_check.py"
SPEC = importlib.util.spec_from_file_location("campaign_check", SCRIPT)
cc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cc)

DONE = ["export", "agent", "collect", "check", "sweep_config", "sweep_snap", "image_check"]


def test_failures_of_the_agent_and_of_the_infrastructure():
    check = {"status": "failed", "done": DONE[:3], "error": "check_instance.sh failed:\nx"}
    assert cc.failure(check) == ("check", "check_instance.sh failed:", True)
    sims = {"status": "failed", "done": DONE, "error": "x wrote no sweep.json in 2 jobs"}
    assert cc.failure(sims)[0] == "sweep_jobs" and not cc.failure(sims)[2]
    # every attempt is the agent's (runs on a failing server are no attempts)
    agent = {"status": "failed", "done": DONE[:1], "error": "the agent failed 3 times",
             "data": {"agent_runs": [{"result": {"errors": ["no rule written"]}}]}}
    assert cc.failure(agent) == ("agent", "the agent failed 3 times", True)
    # no attempt of the agent's: all its runs were lost
    lost = {"status": "failed", "done": DONE[:1], "error": "4 agent runs lost: x",
            "data": {"lost_runs": [{}] * 4}}
    assert not cc.failure(lost)[2]
    # check_instance.sh could not read the worktree: the driver's side
    driver = {"status": "failed", "done": DONE[:3],
              "error": "check_instance.sh failed:\nFAIL: cannot diff a..b"}
    assert not cc.failure(driver)[2]
    # every sim failed in the version's own rule (pipeline.rule_code_error)
    rule = {"status": "failed", "done": DONE + ["sweep_jobs"],
            "error": "the rule's code failed in the sweep sims: RuntimeError: x"}
    assert cc.failure(rule) == ("sweep_fetch", rule["error"], True)


def test_how_runs_ended_is_reported_never_a_verdict(tmp_path, monkeypatch, capsys):
    import sys
    wt = tmp_path / "worktrees"
    (wt / "pfx-1/.claude").mkdir(parents=True)
    (wt / "pfx-1/.claude/policy_finder.json").write_text(json.dumps({"version": 1}))
    runs = [{"run_id": "apt-1", "status": "expired", "time_limit_s": 5400,
             "opencode_time_limit_s": 4800, "result": {"seconds": 4800}},
            {"run_id": "apt-2", "status": "succeeded", "result": {
                "seconds": 900, "ended_by": "tool_budget"}},
            {"run_id": "apt-3", "status": "succeeded", "result": {
                "seconds": 600, "ended_by": "finished"}}]
    (wt / "pfx-1.state.json").write_text(json.dumps({
        "status": "scored", "done": DONE, "data": {"agent_runs": runs}}))
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    out = tmp_path / "limits.json"
    monkeypatch.setattr(sys, "argv", ["campaign_check.py", "resume", "pfx-1", "--expect",
                                      "scored", "--json-out", str(out)])
    assert cc.main() == 0
    report = json.loads(out.read_text())
    assert report["ended_by"] == {"expired": ["pfx-1 apt-1"], "tool_budget": ["pfx-1 apt-2"],
                                  "finished": ["pfx-1 apt-3"]}
    assert report["agent_run_seconds"]["limits"][0]["longest_share_of_opencode_limit"] == 1.0
    assert "expired 1, finished 1, tool_budget 1" in capsys.readouterr().out


def test_the_single_idea_load_gate_counts_the_agents_generation(tmp_path, monkeypatch,
                                                                 capsys):
    import sys
    camp = tmp_path / "si.yml"
    camp.write_text("prefix: pfx\nmode: single_idea\nn_fresh: 2\ngenerations: 1\n"
                    "top_k: 2\nmin_params: 0\nmax_params: 0\n")
    (tmp_path / "campaign").mkdir()
    (tmp_path / "campaign/si.json").write_text(json.dumps({"generations": [
        {"index": 1, "finished": True,
         "members": [{"name": "pfx-1", "version": 1}, {"name": "pfx-2", "version": 1}]},
        {"index": 2, "finished": True,
         "members": [{"name": "pfx-1", "version": 2}, {"name": "pfx-2", "version": 2}]},
    ]}))
    wt = tmp_path / "worktrees"
    wt.mkdir()
    for stem in ("pfx-1", "pfx-2", "pfx-1-v2"):  # the seeds, and one agent version
        (wt / f"{stem}.state.json").write_text(json.dumps(
            {"status": "scored", "done": DONE, "data": {"score": {"pool": 60.0}}}))
    (wt / "pfx-2-v2.state.json").write_text(json.dumps(
        {"status": "failed", "done": DONE[:3], "error": "check_instance.sh failed:\nx",
         "data": {"agent_runs": [{"status": "succeeded", "result": {}}]}}))
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    for n, code in ((2, 1), (1, 0)):
        monkeypatch.setattr(sys, "argv", ["campaign_check.py", "campaign", str(camp),
                                          "--expect", "finished", "--min-first-scored",
                                          str(n)])
        assert cc.main() == code
        # the seeds (both scored) are not the generation the gate counts
        assert "first generation: 1 of 2 scored" in capsys.readouterr().out


def test_endpoint_runs_can_gate(tmp_path, monkeypatch):
    import sys
    wt = tmp_path / "worktrees"
    (wt / "pfx-1/.claude").mkdir(parents=True)
    (wt / "pfx-1/.claude/policy_finder.json").write_text(json.dumps({"version": 1}))
    (wt / "pfx-1.state.json").write_text(json.dumps({
        "status": "scored", "done": DONE, "data": {
            "agent_runs": [{"run_id": "apt-1", "status": "succeeded", "result": {}}],
            "endpoint_runs": [{"run_id": "apt-0"}]}}))
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["campaign_check.py", "resume", "pfx-1", "--expect",
                                      "scored", "--no-endpoint-runs"])
    assert cc.main() == 1  # a run on a failing server, in a version that scored


def test_versions_that_needed_more_than_one_attempt_are_counted(tmp_path, monkeypatch,
                                                               capsys):
    import sys
    wt = tmp_path / "worktrees"
    (wt / "pfx-1/.claude").mkdir(parents=True)
    (wt / "pfx-1/.claude/policy_finder.json").write_text(json.dumps({"version": 1}))
    runs = [{"run_id": "apt-1", "status": "succeeded", "rejected": ["no section"],
             "result": {}}, {"run_id": "apt-2", "status": "succeeded", "result": {}}]
    (wt / "pfx-1.state.json").write_text(json.dumps({
        "status": "scored", "done": DONE, "data": {"agent_runs": runs}}))
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    out = tmp_path / "limits.json"
    monkeypatch.setattr(sys, "argv", ["campaign_check.py", "resume", "pfx-1", "--expect",
                                      "scored", "--json-out", str(out)])
    assert cc.main() == 0
    assert json.loads(out.read_text())["attempts"] == {"pfx-1": 2}
    assert "needed more than one attempt: 1 of 1" in capsys.readouterr().out
