"""pipeline.py's agent step: an attempt is judged by what it left (the
acceptance check), however the session ended; failed attempts are counted."""

import contextlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "policy_finder"
sys.path.insert(0, str(HERE))
SPEC = importlib.util.spec_from_file_location("pipeline_agent", HERE / "pipeline.py")
pl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pl)


@pytest.fixture
def version(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    make_run(tmp_path, "pf-x", {"name": "pf-x", "rule_name": "pf-x", "version": 1,
                                "model": "q/c", "base_url": "http://x"})
    sleeps = []
    monkeypatch.setattr(pl.time, "sleep", sleeps.append)
    monkeypatch.setattr(pl.agent_runner, "slot", lambda d: contextlib.nullcontext(0))
    monkeypatch.setattr(pl.export_instance, "build", lambda *a: None)
    v = pl.Version("pf-x")
    v.data["prompt"] = "Design your rule."
    monkeypatch.setattr(v, "keep_transcripts", lambda run_id: 0)
    v.accepts = []
    monkeypatch.setattr(v, "accept", lambda: v.accepts.pop(0) if v.accepts else [])
    v.sleeps = sleeps
    return v


def summary(status, **extra):
    """The runner's summary (opencode_run.py): failures unless it succeeded."""
    return {"failures": [] if status == "succeeded" else [f"run {status}"], **extra}


def write_rule(version):
    rule = version.exports / version.stem / version.rule
    rule.parent.mkdir(parents=True, exist_ok=True)
    rule.write_text("params: {}\n")


def runs(monkeypatch, version, records):
    queue = list(records)
    monkeypatch.setattr(pl.agent_apptainer, "start", lambda *a, **k: f"r{len(queue)}")

    def finish(run_id, log=print):
        status, report = queue.pop(0)
        return {"status": status, "report": report, "result": summary(status),
                "models": ["local/q/c"]}
    monkeypatch.setattr(pl.agent_apptainer, "finish", finish)


def test_failed_sessions_are_counted_then_fail(version, monkeypatch):
    runs(monkeypatch, version, [("failed", "the runner failed")] * pl.AGENT_ATTEMPTS)
    with pytest.raises(pl.Failed, match=f"failed {pl.AGENT_ATTEMPTS} times"):
        version.step_agent()
    assert len(version.data["agent_runs"]) == pl.AGENT_ATTEMPTS
    assert version.sleeps == []  # the next attempt at once


def test_a_failed_session_is_not_accepted_with_a_rule(version, monkeypatch):
    rule = version.exports / version.stem / version.rule
    rule.parent.mkdir(parents=True)
    rule.write_text("params: {}\n")
    # the runner's verdict arrives as status failed (agent_runner.finish)
    runs(monkeypatch, version, [("failed", "Let me look at the data."),
                                ("succeeded", "the rule and its notes")])
    version.step_agent()
    assert len(version.data["agent_runs"]) == 2
    assert (version.wt_root / "pf-x.report.md").read_text() == "the rule and its notes\n"


def test_an_expired_run_is_a_counted_attempt(version, monkeypatch):
    runs(monkeypatch, version, [("expired", "")] * pl.AGENT_ATTEMPTS)
    with pytest.raises(pl.Failed):
        version.step_agent()
    assert len(version.data["agent_runs"]) == pl.AGENT_ATTEMPTS


def test_every_rerun_starts_from_a_fresh_export(version, monkeypatch):
    builds = []
    monkeypatch.setattr(pl.export_instance, "build", lambda *a: builds.append(1))
    outcomes = iter(["endpoint", "lost", "expired", "failed", "succeeded"])

    def start(*a, **k):
        return f"r{len(builds)}"

    def finish(run_id, log=print):
        what = next(outcomes)
        record = {"status": what, "report": "done" if what == "succeeded" else "",
                  "result": summary(what), "models": []}
        if what == "endpoint":
            raise pl.agent_runner.EndpointError("server down", dict(record, status="failed"))
        return record
    monkeypatch.setattr(pl.agent_apptainer, "start", start)
    monkeypatch.setattr(pl.agent_apptainer, "finish", finish)
    rule = version.exports / version.stem / version.rule
    rule.parent.mkdir(parents=True)
    rule.write_text("params: {}\n")
    monkeypatch.setattr(pl, "AGENT_ATTEMPTS", 5)
    # the first run fails on the endpoint: the version stops (resumable)
    with pytest.raises(pl.agent_runner.EndpointError):
        version.step_agent()
    assert builds == [] and len(version.data["endpoint_runs"]) == 1
    # the resume: each of the next four runs (after an endpoint failure, a lost
    # run, an expired one and a failed one) starts from a fresh export
    version.step_agent()
    assert len(builds) == 4


def test_a_start_that_failed_is_followed_by_a_fresh_export(version, monkeypatch):
    builds = []
    monkeypatch.setattr(pl.export_instance, "build", lambda *a: builds.append(1))
    # every rebuild first takes collected files out of the worktree
    monkeypatch.setattr(version, "uncollect", lambda: builds.append("uncollect"))
    starts = iter([pl.agent_runner.AgentError("worker.json not written"), "r1"])

    def start(*a, **k):
        what = next(starts)
        if isinstance(what, Exception):
            raise what
        return what
    monkeypatch.setattr(pl.agent_apptainer, "start", start)
    monkeypatch.setattr(pl.agent_apptainer, "finish", lambda *a, **k: {
        "status": "succeeded", "report": "done", "result": summary("succeeded"),
        "models": []})
    rule = version.exports / version.stem / version.rule
    rule.parent.mkdir(parents=True)
    rule.write_text("params: {}\n")
    with pytest.raises(pl.agent_runner.AgentError):
        version.step_agent()
    version.step_agent()
    assert builds == ["uncollect", 1]


@pytest.mark.parametrize("setting", ["exp2", "exp1"])
def test_the_seed_notes_use_the_template(tmp_path, monkeypatch, setting):
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    conf = tmp_path / "worktrees/pf-s/.claude/policy_finder.json"
    conf.parent.mkdir(parents=True)
    conf.write_text(json.dumps({"name": "pf-s", "rule_name": "pf-s", "version": 1,
                                "mode": "single_idea", "setting": setting}))
    v = pl.Version("pf-s")
    v.step_export()
    notes = (v.wt / "notes/policy_finder/pf-s.md").read_text()
    assert notes.startswith("# pf-s\n") and "## Rationale" in notes
    assert (v.wt / v.rule).read_text() == (pl.SEEDS / "single_idea.yml").read_text()


def test_a_session_ended_at_a_limit_is_judged_by_what_it_left(version, monkeypatch):
    write_rule(version)
    limits = summary("succeeded", length_stops=2, tool_loop={"repeats": 20},
                     overflow={"overflows": 1, "recovered": True}, timed_out=True)
    monkeypatch.setattr(pl.agent_apptainer, "start", lambda *a, **k: "r1")
    monkeypatch.setattr(pl.agent_apptainer, "finish", lambda *a, **k: {
        "status": "failed", "report": "", "result": limits, "models": []})
    version.step_agent()
    assert len(version.data["agent_runs"]) == 1 and version.sleeps == []


def test_an_attempt_the_acceptance_check_rejects_is_retried(version, monkeypatch):
    write_rule(version)
    version.accepts = [["the notes need the section '## Rule', in order"]]
    runs(monkeypatch, version, [("succeeded", "first"), ("succeeded", "second")])
    version.step_agent()
    first, second = version.data["agent_runs"]
    assert first["rejected"] == ["the notes need the section '## Rule', in order"]
    assert "rejected" not in second
    assert version.sleeps == []  # no rate-limit back-off after a rejection
    assert (version.wt_root / "pf-x.report.md").read_text() == "second\n"


def make_run(tmp_path, name, conf):
    """A run folder by hand (run_store.py): its code, a manifest, the chain's
    working folder with its instance file."""
    code = tmp_path / "code"
    (code / "scripts/policy_finder").mkdir(parents=True)
    (code / "scripts/policy_finder/instance_paths").write_text("/scripts/\n/src/\n")
    (code / "src/sim.py").parent.mkdir(parents=True)
    (code / "src/sim.py").write_text("x = 1\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"commit": "c" * 40}))
    wt = pl.run_store.new_chain(tmp_path, name)
    (wt / ".claude").mkdir()
    (wt / ".claude/policy_finder.json").write_text(json.dumps(conf))
    return wt


def test_a_rejected_attempts_files_leave_the_worktree(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    wt = make_run(tmp_path, "pf-x", {"name": "pf-x", "rule_name": "pf-x", "version": 1})
    helper = wt / "scripts/policy_finder/pf-x/helper.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("recorded\n")
    pl.run_store.record(tmp_path, "pf-x", "pf-x", ["scripts/policy_finder/pf-x"])
    (wt / ".claude/policy_finder.json").write_text(json.dumps(
        {"name": "pf-x", "rule_name": "pf-x-v2", "version": 2}))
    v = pl.Version("pf-x")
    monkeypatch.setattr(pl.export_instance, "collect", lambda *a: [])

    def check(*args, **kwargs):  # the attempt's files, collected; the check fails
        if args[0] != "bash":
            return subprocess.run([str(a) for a in args], cwd=wt, capture_output=True,
                                  text=True)
        for rel in (v.rule, f"notes/policy_finder/{v.stem}.md"):
            (wt / rel).parent.mkdir(parents=True, exist_ok=True)
            (wt / rel).write_text("the attempt's\n")
        helper.write_text("changed\n")
        (helper.parent / "new.py").write_text("new\n")
        return subprocess.CompletedProcess(args, 1, "", "FAIL: no rule\n")
    monkeypatch.setattr(v, "sh", check)
    assert v.accept() == ["no rule"]
    assert not (wt / v.rule).exists() and not list((wt / "notes/policy_finder").glob("*.md"))
    assert helper.read_text() == "recorded\n" and not (helper.parent / "new.py").exists()
    assert pl.run_store.changed(tmp_path, "pf-x") == []


def test_sims_failing_in_the_rules_own_code():
    # pfq2-exp1-20261128-3-v3's sweep (job local-7095): every part and retry
    # failed in the rule's code (a shape the batched sweep has and
    # validate-rule does not)
    log = (Path(__file__).parent / "fixtures/sim_rule_code_error.txt").read_text()
    stem = "pfq2-exp1-20261128-3-v3"
    error = pl.rule_code_error([log, log], stem)
    assert error.startswith("RuntimeError: The size of tensor a (3) must match")
    assert pl.rule_code_error([log], "pfq2-exp1-20261128-3-v2") is None  # another rule
    assert pl.rule_code_error([log, "Start batch 0\n"], stem) is None  # killed, no traceback
    elsewhere = log.replace(f"./configs/managers/rule_based/{stem}.yml",
                            "/opt/algorithmic-institutions/src/aimanager/manager/rule.py")
    assert pl.rule_code_error([elsewhere], stem) is None  # the backend's code
    assert pl.rule_code_error([], stem) is None


def test_a_fit_cut_short_reruns_its_missing_sweep_parts(tmp_path, monkeypatch):
    # pfsi1-exp1-dsv41-high-13-v11 (job 994603 cancelled in its fit, at
    # 20:39): its state says the sweep was fetched, but its parts are gone
    stem, name = "pfsi1-exp1-dsv41-high-13-v11", "pfsi1-exp1-dsv41-high-13"
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    conf = tmp_path / f"worktrees/{name}/.claude/policy_finder.json"
    conf.parent.mkdir(parents=True)
    conf.write_text(json.dumps({"name": name, "rule_name": stem, "version": 11,
                                "model": "q/c", "setting": "exp1"}))
    state = json.loads((Path(__file__).parent / "fixtures/state_fit_without_parts.json")
                       .read_text())
    (tmp_path / f"worktrees/{stem}.state.json").write_text(json.dumps(state))
    v = pl.Version(name)
    submitted, merged = [], []

    def fetch(sha, remote, local, key=None):
        if remote not in submitted:  # the first run's outputs are gone too
            raise pl.local_cluster.NoOutput(remote)
        Path(local).mkdir(parents=True, exist_ok=True)
        part = Path(remote).name
        (Path(local) / "sweep.json").write_text(json.dumps(
            {"points": [{"name": f"{stem}_s{part}"}]}))
        return 1

    def submit(config, sha, run_group=None):
        submitted.append(config.replace(pl.CONFIG_DIR, pl.OUT_DIR).replace(".yml", ""))
        return f"job-{len(submitted)}"
    monkeypatch.setattr(pl.local_cluster, "fetch", fetch)
    monkeypatch.setattr(pl.local_cluster, "submit", submit)
    monkeypatch.setattr(pl.local_cluster, "wait", lambda jobs: None)
    monkeypatch.setattr(pl.local_cluster, "lost", lambda job: False)
    monkeypatch.setattr(v, "py", lambda *a: merged.append(a))
    monkeypatch.setattr(v, "record", lambda paths, what: "c0ffee")
    v.step_fit()
    assert len(submitted) == 32  # every missing part rerun once
    assert all(len(jobs) == 2 for jobs in v.data["sweep_jobs"].values())
    assert merged[0][0] == "merge_sweeps.py" and merged[1][0] == "fit_surrogate.py"
    assert v.data["fit_record"] == "c0ffee"
    assert not (v.wt_root / f"{stem}.sweep_parts").exists()  # removed after the record


def test_lost_runs_stop_the_version_as_a_resumable_error(version, monkeypatch):
    monkeypatch.setattr(pl.agent_apptainer, "start", lambda *a, **k: "r1")
    monkeypatch.setattr(pl.agent_apptainer, "finish", lambda *a, **k: {
        "status": "lost", "report": "", "result": {}, "models": [], "error": "job ended"})
    monkeypatch.setattr(pl, "STEPS", ("agent",))
    state = version.run()
    assert state["status"] == "error" and "agent runs lost in a row" in state["error"]
    assert len(version.data["lost_runs"]) == pl.AGENT_ATTEMPTS + 1
    assert version.data["agent_runs"] == []  # none of them an attempt


def test_an_accepted_attempt_is_not_redone_after_a_kill(version, monkeypatch):
    write_rule(version)
    runs(monkeypatch, version, [("succeeded", "the report")])
    version.step_agent()
    assert version.data["agent_runs"][-1]["accepted"] is True
    # killed before the step was saved: the resume starts no session
    monkeypatch.setattr(pl.agent_apptainer, "start", lambda *a, **k: pytest.fail("started"))
    version.step_agent()
    assert len(version.data["agent_runs"]) == 1


def test_the_acceptance_check_validates_in_the_sim_image(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    conf = tmp_path / "worktrees/pf-x/.claude/policy_finder.json"
    conf.parent.mkdir(parents=True)
    conf.write_text(json.dumps({"name": "pf-x", "rule_name": "pf-x", "version": 1,
                                "model": "q/c"}))
    v = pl.Version("pf-x")
    monkeypatch.setattr(pl.export_instance, "collect", lambda *a: [])
    calls = []
    monkeypatch.setattr(v, "sh", lambda *a, **k: calls.append(k["env"]) or
                        subprocess.CompletedProcess(a, 0, "", ""))
    assert v.accept() == []
    assert calls[0].get("PF_VALIDATE_PYTHON") == str(pl.MAIN / "infra/dais/sim_python.sh")
    assert (pl.MAIN / "infra/dais/sim_python.sh").exists()


def test_the_report_is_written_before_the_accepted_attempt_is_saved(version, monkeypatch):
    write_rule(version)
    runs(monkeypatch, version, [("succeeded", "the report")])
    report = version.wt_root / "pf-x.report.md"
    seen = []
    monkeypatch.setattr(version, "save", lambda: seen.append(
        (len(version.data["agent_runs"]), report.exists())))
    version.step_agent()
    # when the accepted attempt is first saved, its report is there
    assert (1, True) in seen and (1, False) not in seen


def test_lost_runs_count_only_in_a_row(version, monkeypatch):
    # lost runs between attempts: never AGENT_ATTEMPTS + 1 of them in a row
    write_rule(version)
    limit = 3
    monkeypatch.setattr(pl, "AGENT_ATTEMPTS", limit)
    outcomes = ([("lost", "")] * limit + [("failed", "")]) * 2 + [("succeeded", "done")]
    queue = list(outcomes)
    monkeypatch.setattr(pl.agent_apptainer, "start", lambda *a, **k: "r1")

    def finish(run_id, log=print):
        status, report = queue.pop(0)
        return {"status": status, "report": report, "result": summary(status),
                "models": [], "error": "job ended" if status == "lost" else None}
    monkeypatch.setattr(pl.agent_apptainer, "finish", finish)
    version.step_agent()
    assert len(version.data["lost_runs"]) == 2 * limit
    assert version.data["agent_runs"][-1]["accepted"] is True



def test_records_snapshots_and_the_version_folder(tmp_path, monkeypatch):
    """The sweep configs are recorded, their snapshot is the record; a
    changed record fails the version; the end of a run archives the version
    and uploads it when scored or failed, an upload's failure aside."""
    monkeypatch.setenv("PF_RUNS", str(tmp_path))
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    monkeypatch.setenv("PF_LOCAL_ROOT", str(tmp_path / "local_cluster"))
    wt = make_run(tmp_path, "pf-x", {"name": "pf-x", "rule_name": "pf-x", "version": 1,
                                     "model": "q/c"})
    v = pl.Version("pf-x")
    config = f"{pl.CONFIG_DIR}/pf-x_sweep.yml"
    (wt / config).parent.mkdir(parents=True)
    (wt / config).write_text("managers: {}\n")
    v.data["sweep_record"] = v.record([config], "sweep configs")
    v.step_sweep_snap()
    assert v.data["sweep_sha"] == v.data["sweep_record"]
    tree = pl.local_cluster.tree(v.data["sweep_sha"])
    assert (tree / config).read_text() == "managers: {}\n"
    assert (tree / "src/sim.py").exists()
    # a step redone records its files again: another record, another snapshot
    (wt / config).write_text("managers: {a: 1}\n")
    assert v.record([config], "sweep configs") != v.data["sweep_record"]
    with pytest.raises(pl.Failed, match="changed after record"):
        v.snapshot("sweep_record")
    v.data["final_record"] = "0" * 64
    with pytest.raises(pl.Failed, match="changed after record"):
        v.snapshot("final_record")
    uploads = []
    monkeypatch.setattr(pl.run_store, "sync", lambda run, stem, log: uploads.append(stem))
    monkeypatch.setattr(pl, "STEPS", ())
    monkeypatch.delenv("PF_S3_URI", raising=False)
    assert v._run()["status"] == "scored" and uploads == []
    folder = tmp_path / "chains/pf-x/versions/pf-x"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "scored" and manifest["model"] == "q/c"
    assert (folder / "state.json").exists() and (folder / "pipeline.log").exists()
    monkeypatch.setenv("PF_S3_URI", "s3://b/runs")
    v.state["status"] = "running"
    assert v._run()["status"] == "scored" and uploads == ["pf-x"]
    monkeypatch.setattr(pl, "STEPS", ("agent",))
    monkeypatch.setattr(v, "step_agent", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    v.state.update(status="running", done=[])
    assert v._run()["status"] == "error" and uploads == ["pf-x"]  # resumable: no upload
