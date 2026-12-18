"""Tests for scripts/policy_finder/local_cluster.py: the slicing,
snapshots and the pool, on the host (PF_LOCAL_CONTAINER=none) with a fake
`python -m aimanager simulate`."""

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "policy_finder"
sys.path.insert(0, str(HERE))
import local_cluster as lc  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "reevaluate", HERE.parents[1] / "infra/dais/reevaluate.py")
rv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rv)

FAKE_SIM = """import json, os, sys, time
config = sys.argv[2]
out = open(config).read().split()[1]
if "fail" in config or os.path.exists("FAIL_ALL"):
    sys.exit(3)
if "slow" in config:
    time.sleep(30)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "sweep.json"), "w") as f:
    json.dump({"threads": os.environ["OMP_NUM_THREADS"]}, f)
"""


@pytest.mark.parametrize("points, per_point, setting, expected", [
    (256, 500, "exp2", (32, True)),     # a real sweep: 32 slices of 4000
    (16, 20, "exp2", (1, True)),        # the smoke size
    (1, 500, "exp2", (1, True)),        # the seed: one point
    (100, 500, "exp1", (25, True)),     # 13 to 24 parts give odd ones
    (11, 500, "exp2", (2, True)),       # a design of few distinct points
    (3, 100, "exp2", (1, True)),        # never more parts than points
    (2, 10000, "exp2", (2, True)),      # more episodes than parts of 4000 hold
])
def test_sweep_parts(monkeypatch, points, per_point, setting, expected):
    monkeypatch.delenv("PF_LOCAL_PART_EPISODES", raising=False)
    assert lc.sweep_parts(points, per_point, setting, 125000) == expected


def test_batches_match_generate_sim_config():
    gsc = pytest.importorskip("generate_sim_config")
    import yaml

    for setting, spec in gsc.SETTINGS.items():
        template = yaml.safe_load((gsc.ROOT / spec["template"]).read_text())
        batch = spec["overrides"].get("episode_batch_size",
                                      template.get("episode_batch_size", 1))
        assert lc.SWEEP_BATCH[setting] == batch


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A run's code/ with a fake simulator, and the pool's settings."""
    main = tmp_path / "code"
    (main / "src/aimanager").mkdir(parents=True)
    (main / "src/aimanager/__init__.py").write_text("")
    (main / "src/aimanager/__main__.py").write_text(FAKE_SIM)
    for name in ("ok1", "ok2", "fail", "slow"):
        (main / f"configs/{name}.yml").parent.mkdir(exist_ok=True)
        (main / f"configs/{name}.yml").write_text(f"output_dir: plots/{name}\n")
    monkeypatch.setattr(lc, "MAIN", main)
    monkeypatch.setenv("PF_LOCAL_ROOT", str(tmp_path / "pool"))
    monkeypatch.setenv("PF_POOL_LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("PF_LOCAL_CONTAINER", "none")
    monkeypatch.setenv("PF_POOL_CPUS", "0")
    monkeypatch.delenv("PF_SIM_THREADS", raising=False)
    return main


def snap(code, files=None):
    return lc.snapshot(code, "c0ffee", files)


def test_snapshot_pool_and_fetch(repo, tmp_path):
    sha = snap(repo)
    assert snap(repo) == sha  # reused
    assert (lc.tree(sha) / "configs/ok1.yml").exists()
    jobs = [lc.submit(f"configs/{n}.yml", sha) for n in ("ok1", "ok2", "fail")]
    assert len(set(jobs)) == 3
    lc.wait(jobs, poll=0.2)
    assert not lc.queue()
    codes = [lc.status(j)["exit_code"] for j in jobs]
    assert codes == [0, 0, 3]
    # one slot: the three sims ran one after another
    spans = sorted((lc.status(j)["started_at"], lc.status(j)["finished_at"]) for j in jobs)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert not list(lc.active_dir().iterdir())  # the index is emptied
    assert lc.fetch(sha, "plots/ok1", tmp_path / "out") > 0
    # one thread per sim, and the settings kept with the job
    assert json.loads((tmp_path / "out/sweep.json").read_text()) == {"threads": "1"}
    assert json.loads((lc.job_dir(jobs[0]) / "job.json").read_text())["threads"] == 1
    with pytest.raises(lc.NoOutput):
        lc.fetch(sha, "plots/fail", tmp_path / "none")


def test_a_dead_worker_leaves_the_queue(repo):
    folder = lc.root() / "jobs" / "local-99"
    folder.mkdir(parents=True)
    done = subprocess.Popen(["true"])
    done.wait()
    (folder / "worker.json").write_text(
        json.dumps({"host": socket.gethostname(), "pid": done.pid}))
    assert "local-99" not in lc.queue()
    (folder / "worker.json").write_text(json.dumps({"host": "elsewhere", "pid": 1}))
    assert "local-99" not in lc.queue()


def test_cleanup_keeps_a_snapshot_in_use(repo):
    sha = snap(repo)
    folder = lc.root() / "jobs" / "local-7"
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps({"sha": sha}))
    (folder / "worker.json").write_text(
        json.dumps({"host": socket.gethostname(), "pid": os.getpid()}))
    lc.active_dir().mkdir(parents=True)
    (lc.active_dir() / "local-7").touch()
    assert not lc.cleanup(sha) and lc.tree(sha).exists()  # a live job runs on it
    (folder / "status.json").write_text(json.dumps({"state": "done"}))
    assert lc.cleanup(sha) and not (lc.root() / "snapshots" / sha).exists()
    assert snap(repo) == sha and lc.tree(sha).exists()  # made afresh


def test_a_snapshot_lays_the_chains_files_over_the_code(repo, tmp_path):
    """The id is the record's (run_store.snapshot_id): the code commit and the
    files' hashes, in any order; the tree holds copies, never links."""
    rule = tmp_path / "recorded/rule.yml"
    rule.parent.mkdir()
    rule.write_text("params: {}\n")
    files = {"configs/managers/rule_based/r.yml": rule,
             "configs/ok1.yml": tmp_path / "recorded/ok1.yml"}
    files["configs/ok1.yml"].write_text("output_dir: plots/other\n")
    sha = snap(repo, files)
    assert sha == lc.run_store.snapshot_id("c0ffee", {
        rel: lc.run_store.sha256(path) for rel, path in files.items()})
    assert sha == snap(repo, dict(reversed(list(files.items())))) != snap(repo)
    assert sha != lc.snapshot(repo, "other", files)
    tree = lc.tree(sha)
    assert (tree / "configs/managers/rule_based/r.yml").read_text() == "params: {}\n"
    assert (tree / "configs/ok1.yml").read_text() == "output_dir: plots/other\n"
    assert (tree / "src/aimanager/__main__.py").stat().st_nlink == 1
    assert (tree / "artifacts").is_dir()
    (tree / "src/aimanager/__init__.py").write_text("changed")  # a sim writes here
    assert (repo / "src/aimanager/__init__.py").read_text() == ""


def test_reevaluate_slice_count():
    assert rv.slice_count([0.6, None, 0.3], 0.3) == (0.6, 4)
    assert rv.slice_count([0.1], 0.3) == (0.1, 1)  # at least one slice
    assert rv.slice_count([0.0, None], 0.3, slices=3) == (0.0, 3)
    for ses, slices in (([0.0, None], None), ([], None), ([0.5], 0)):
        with pytest.raises(SystemExit):
            rv.slice_count(ses, 0.3, slices)


def test_reevaluate_keeps_only_the_gp_peak():
    final = {"seed": 1000, "n_episodes": 2000, "episode_batch_size": 1000,
             "managers": {"ah": {}, "r-v2_gp": {"params": {"a": 1}}, "r-v2_s003": {}},
             "pairings": [{"name": "x", "group_0": "r-v2_gp", "group_1": "ah"},
                          {"name": "y", "group_0": "r-v2_s003", "group_1": "ah"}]}
    config = rv.gp_config(final, "r-v2_gp", 100000, "plots/x")
    assert list(config["managers"]) == ["ah", "r-v2_gp"] and len(config["pairings"]) == 1
    assert config["seed"] == 100000 and rv.batches(config) == 2
    assert rv.combine([(70.0, 1.2), (72.0, 1.2)]) == (71.0, pytest.approx(1.2 / 2 ** 0.5))


def test_reevaluate_curve_selects_on_recorded_scores():
    rows = [
        {"generation": 1, "stem": "a", "recorded": 70.0, "recorded_se": 1,
         "reevaluated": 68.0, "reevaluated_se": 0.3},
        {"generation": 1, "stem": "b", "recorded": 69.0, "recorded_se": 1,
         "reevaluated": 69.5, "reevaluated_se": 0.3},
        {"generation": 2, "stem": "b-v2", "recorded": None, "recorded_se": None,
         "reevaluated": None, "reevaluated_se": None},  # no final
        {"generation": 3, "stem": "a-v3", "recorded": 71.0, "recorded_se": 1,
         "reevaluated": 70.0, "reevaluated_se": 0.4},
    ]
    # common seeds: slice j of each version shares a large game effect
    slices = {"a": [(60.0, 1), (70.0, 1), (74.0, 1)],
              "a-v3": [(62.5, 1), (71.5, 1), (76.0, 1)]}
    for r in rows:
        r["lineage"] = r["stem"].split("-")[0]
    points = rv.curve(rows, slices)
    assert [p["best_so_far"] for p in points] == ["a", "a", "a-v3"]
    assert points[-1]["gain_vs_first"] == pytest.approx(2.0)
    # paired: the se of the differences (2.5, 1.5, 2.0), not of the scores
    assert points[-1]["gain_se"] == pytest.approx(0.5 / 3 ** 0.5)
    # the campaign's result: the rule its search selected, at its re-evaluation
    assert rv.selected(rows, points) == {
        "stem": "a-v3", "generation": 3, "lineage": "a", "recorded": 71.0,
        "recorded_se": 1, "reevaluated": 70.0, "reevaluated_se": 0.4}
    assert "selected: a-v3, re-evaluated 70.00 +- 0.40" in rv.report(
        points, rv.selected(rows, points))


@pytest.mark.parametrize("points", [11, 151, 230, 255])
def test_aligned_parts_play_the_whole_sims_batches(points):
    """A split marked aligned starts every part at the whole sim's batch (the
    seeds build_sim_configs gives the parts); one not marked aligned does not."""
    gsc = pytest.importorskip("generate_sim_config")
    rule = gsc.ROOT / "configs/managers/rule_based/levin_sigmoid.yml"
    design = [{"x": float(i)} for i in range(points)]
    n, ok = lc.sweep_parts(points, 500, "exp2", 125000)
    assert 1 <= n <= points
    configs = gsc.build_sim_configs(rule, design, 500, 42, n, "exp2")
    starts = lc.edges(points, n)
    batch = configs[0][1]["episode_batch_size"]
    matches = [cfg["seed"] - 42 == starts[k] * 500 / batch
               for k, (_, cfg) in enumerate(configs)]
    assert all(matches) == ok


def test_lost_worker_and_timeout(repo, monkeypatch):
    sha = snap(repo)
    folder = lc.root() / "jobs" / "local-98"
    folder.mkdir(parents=True)
    done = subprocess.Popen(["true"])
    done.wait()
    (folder / "worker.json").write_text(
        json.dumps({"host": socket.gethostname(), "pid": done.pid}))
    (folder / "status.json").write_text(json.dumps({"state": "running"}))
    assert lc.lost("local-98") and "local-98" not in lc.queue()
    monkeypatch.setenv("PF_LOCAL_JOB_SECONDS", "1")
    job = lc.submit("configs/slow.yml", sha)
    lc.wait([job], poll=0.2)
    assert lc.status(job)["exit_code"] == 124 and not lc.lost(job)


def test_a_rerun_never_returns_an_old_result(repo, tmp_path):
    sha = snap(repo)
    first = lc.submit("configs/ok1.yml", sha)
    lc.wait([first], poll=0.2)
    assert (lc.tree(sha) / "plots/ok1/sweep.json").exists()
    (lc.tree(sha) / "FAIL_ALL").touch()  # the same config, now failing
    again = lc.submit("configs/ok1.yml", sha)
    lc.wait([again], poll=0.2)
    assert lc.status(again)["exit_code"] == 3
    with pytest.raises(lc.NoOutput):
        lc.fetch(sha, "plots/ok1", tmp_path / "stale")


def test_another_nodes_jobs_are_left_alone(repo):
    """A queue poll never drops another node's index entries."""
    other = lc.jobs_dir() / "active" / "other-node"
    other.mkdir(parents=True)
    (other / "local-5").touch()
    folder = lc.jobs_dir() / "local-5"
    folder.mkdir()
    (folder / "worker.json").write_text(json.dumps({"host": "other-node", "pid": 1}))
    assert lc.queue() == set() and (other / "local-5").exists()
    assert lc.lost("local-5")  # this host cannot wait for it: rerun here


def test_a_worker_that_cannot_start_is_failed_not_lost(repo, tmp_path, monkeypatch):
    sha = snap(repo)
    (tmp_path / "not-a-dir").write_text("")
    monkeypatch.setenv("PF_POOL_LOCKS", str(tmp_path / "not-a-dir"))
    job = lc.submit("configs/ok1.yml", sha)
    lc.wait([job], poll=0.2)
    assert lc.status(job)["exit_code"] == lc.WORKER_EXIT["setup"] and not lc.lost(job)


def test_half_written_files_are_tolerated(repo):
    lc.active_dir().mkdir(parents=True)
    folder = lc.jobs_dir() / "local-3"
    folder.mkdir()
    (folder / "worker.json").write_text("")  # a poll between creation and write
    (lc.active_dir() / "local-3").touch()
    assert lc.queue() == {"local-3"} and not lc.lost("local-3")
    (lc.jobs_dir() / "next_id").write_text("")  # cut short by a kill
    sha = snap(repo)
    assert lc.submit("configs/ok1.yml", sha) == "local-4"


def test_prune_removes_old_done_and_lost_jobs_only(repo):
    import time

    old = time.time() - 30 * 86400
    jobs = lc.jobs_dir()
    for name, state in (("local-1", {"state": "done", "finished_at": old}),
                        ("local-2", {"state": "running"}),  # lost: worker gone
                        ("local-3", {"state": "done", "finished_at": time.time()})):
        (jobs / name).mkdir(parents=True)
        (jobs / name / "status.json").write_text(json.dumps(state))
        (jobs / name / "worker.json").write_text(
            json.dumps({"host": socket.gethostname(), "pid": 999999999}))
        if name != "local-3":
            os.utime(jobs / name, (old, old))
    lc.prune(days=7)
    assert sorted(p.name for p in jobs.glob("local-*")) == ["local-3"]
    (jobs / "local-4").mkdir()
    os.utime(jobs / "local-4", (old, old))
    lc.prune(days=7)  # within the hour: not run again
    assert (jobs / "local-4").exists()


def test_cleanup_drops_entries_of_gone_slurm_jobs(repo, monkeypatch):
    sha = snap(repo)
    other = lc.jobs_dir() / "active" / "node-a"
    other.mkdir(parents=True)
    (other / "local-8").touch()
    folder = lc.jobs_dir() / "local-8"
    folder.mkdir()
    (folder / "job.json").write_text(json.dumps({"sha": sha}))
    (folder / "worker.json").write_text(
        json.dumps({"host": "node-a", "pid": 1, "slurm_job": "42"}))
    monkeypatch.setattr(lc, "_slurm_job_gone", lambda job, cache=None: False)
    assert not lc.cleanup(sha)  # node-a's job may still run on it
    monkeypatch.setattr(lc, "_slurm_job_gone", lambda job, cache=None: job == "42")
    assert lc.cleanup(sha) and not (other / "local-8").exists()


def test_reevaluate_reads_the_run_folder_and_plays_other_code(tmp_path, monkeypatch):
    """A version's rule and final config come from its version folder, else
    from the working folder; --code replaces the run's src/aimanager."""
    sys.path.insert(0, str(HERE))
    import run_store

    run = tmp_path / "run"
    (run / "code/src/aimanager").mkdir(parents=True)
    (run / "code/src/aimanager/sim.py").write_text("old")
    (run / "code/src/aimanager/gone.py").write_text("old")
    (run / "code/rule.yml").write_text("rule old")
    (run / "manifest.json").write_text(json.dumps({"commit": "a" * 40}))
    stem, name = "pf-1-v2", "pf-1"
    rel = {"rule": f"configs/managers/rule_based/{stem}.yml",
           "config": f"{rv.CONFIGS}/{stem}_sweep_final.yml",
           "final": f"{rv.OUT}/{stem}_sweep/final/sweep.json"}
    wt = run / "worktrees" / name
    for key, text in (("rule", "params: {}\n"), ("config", "n_episodes: 2000\n"),
                      ("final", json.dumps({"best_name": f"{stem}_gp", "points": []}))):
        (wt / rel[key]).parent.mkdir(parents=True, exist_ok=True)
        (wt / rel[key]).write_text(text)
    monkeypatch.delenv("PF_WORKTREE_ROOT", raising=False)
    files, config, final = rv.version_files(run, name, stem)
    assert files == {rel["rule"]: wt / rel["rule"], rel["config"]: wt / rel["config"]}
    assert config == {"n_episodes": 2000} and final["best_name"] == f"{stem}_gp"
    # recorded: from the version folder
    (run / "code/scripts/policy_finder").mkdir(parents=True)
    run_store.record(run, name, stem, list(rel.values()))
    (wt / rel["rule"]).unlink()
    files, _, _ = rv.version_files(run, name, stem)
    assert files[rel["rule"]] == run / f"chains/{name}/versions/{stem}/rule/{stem}.yml"
    assert rv.version_files(run, name, "pf-1-v3") is None  # no final
    with pytest.raises(SystemExit, match="no chain"):
        rv.version_files(run, "pf-missing", "pf-missing")
    # another ref's simulator code on the run's code
    main = tmp_path / "m"
    (main / "src/aimanager").mkdir(parents=True)
    (main / "src/aimanager/sim.py").write_text("new")
    git = ["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-qm", "new"], check=True)
    monkeypatch.setattr(rv, "MAIN", main)
    folder, code_id = rv.code_tree(run / "code", "a" * 40, "HEAD", tmp_path / "out")
    assert (folder / "src/aimanager/sim.py").read_text() == "new"
    assert not (folder / "src/aimanager/gone.py").exists()
    assert (folder / "rule.yml").read_text() == "rule old"
    assert code_id.startswith("a" * 40 + "+src/aimanager@")


def test_a_sim_must_import_the_snapshots_aimanager(repo, tmp_path):
    """A snapshot without its own aimanager (the venv's would be imported)
    fails the sim instead of running other code."""
    shutil.rmtree(repo / "src/aimanager")  # as git archive leaves it: no empty folder
    sha = snap(repo)
    job = lc.submit("configs/ok1.yml", sha)
    lc.wait([job], poll=0.2)
    assert lc.status(job)["exit_code"] == lc.WORKER_EXIT["foreign_code"]
    assert "aimanager from" in (lc.job_dir(job) / "sim.log").read_text()


def test_squeue_is_asked_once_per_slurm_job(repo, monkeypatch):
    sha = snap(repo)
    other = lc.jobs_dir() / "active" / "node-a"
    other.mkdir(parents=True)
    for n in range(20, 25):  # five jobs of one Slurm job on another node
        (other / f"local-{n}").touch()
        (lc.jobs_dir() / f"local-{n}").mkdir()
        (lc.jobs_dir() / f"local-{n}" / "worker.json").write_text(
            json.dumps({"host": "node-a", "pid": 1, "slurm_job": "77"}))
        (lc.jobs_dir() / f"local-{n}" / "job.json").write_text(json.dumps({"sha": sha}))
    calls = []
    real = lc._slurm_job_gone

    def counted(job, cache=None):
        if cache is None:
            calls.append(job)
            return False
        return real(job, cache)

    monkeypatch.setattr(lc, "_slurm_job_gone", counted)
    assert not lc.cleanup(sha) and calls == ["77"]


def test_a_worker_ended_with_its_slurm_job_is_lost(repo):
    import signal
    import time

    sha = snap(repo)
    job = lc.submit("configs/slow.yml", sha)
    for _ in range(100):  # until its sim runs
        if lc.status(job).get("state") == "running":
            break
        time.sleep(0.1)
    pid = json.loads((lc.job_dir(job) / "worker.json").read_text())["pid"]
    os.kill(pid, signal.SIGTERM)
    lc.wait([job], poll=0.2)
    assert lc.lost(job) and lc.status(job)["state"] == "running"


def test_reevaluate_resumes_from_finished_slices(tmp_path, monkeypatch):
    """--resume: a slice whose sweep.json an earlier run fetched is read, not
    run again; the others run on the seeds a run from scratch gives them."""
    import types

    import yaml
    final = {"seed": 1000, "n_episodes": 2000, "episode_batch_size": 1000,
             "managers": {"ah": {}, "r_gp": {"params": {"a": 1}}},
             "pairings": [{"name": "x", "group_0": "r_gp", "group_1": "ah"}]}
    out = tmp_path / "out"
    done = out / "slices" / "r_r01"  # slice 1 finished, slice 0 not
    done.mkdir(parents=True)
    (done / "sweep.json").write_text(json.dumps(
        {"points": [{"name": "r_gp", "pool": 70.0, "pool_se": 1.0}]}))
    submitted = []
    tree = tmp_path / "tree"
    monkeypatch.setattr(rv.local_cluster, "snapshot", lambda *a: "sha")
    monkeypatch.setattr(rv.local_cluster, "snapshot_id", lambda *a: "sha")
    monkeypatch.setattr(rv.local_cluster, "tree", lambda sha: tree)

    def submit(config, sha, run_group=None):
        submitted.append(yaml.safe_load((tree / config).read_text()))
        return f"job-{len(submitted)}"
    monkeypatch.setattr(rv.local_cluster, "submit", submit)
    monkeypatch.setattr(rv.local_cluster, "wait", lambda jobs: None)
    monkeypatch.setattr(rv.local_cluster, "status", lambda job: {"exit_code": 0})

    def fetch(sha, remote, local, *a):
        Path(local).mkdir(parents=True, exist_ok=True)
        (Path(local) / "sweep.json").write_text(json.dumps(
            {"points": [{"name": "r_gp", "pool": 72.0, "pool_se": 1.0}]}))
    monkeypatch.setattr(rv.local_cluster, "fetch", fetch)
    args = types.SimpleNamespace(seed=100000, code=None, references_only=False,
                                 resume=True)
    results, refs = rv.run_slices(args, {"r": ({}, final, "r_gp")}, 2, out, {}, {})
    assert len(submitted) == 1 and submitted[0]["seed"] == 100000  # slice 0's seed
    # by slice: slice 0 (run now) first, slice 1 (finished before) second
    assert results["r"] == [(72.0, 1.0), (70.0, 1.0)]


def _fake_pool(monkeypatch, tmp_path, submitted):
    tree = tmp_path / "tree"
    monkeypatch.setattr(rv.local_cluster, "snapshot", lambda *a: "sha")
    monkeypatch.setattr(rv.local_cluster, "snapshot_id", lambda *a: "sha")
    monkeypatch.setattr(rv.local_cluster, "tree", lambda sha: tree)
    monkeypatch.setattr(rv, "git", lambda *a, **k: "headsha")

    def submit(config, sha, run_group=None):
        import yaml
        submitted.append((Path(config).stem, yaml.safe_load((tree / config).read_text())))
        return f"job-{len(submitted)}"
    monkeypatch.setattr(rv.local_cluster, "submit", submit)
    monkeypatch.setattr(rv.local_cluster, "wait", lambda jobs: None)
    monkeypatch.setattr(rv.local_cluster, "status", lambda job: {"exit_code": 0})

    def fetch(sha, remote, local, *a):
        Path(local).mkdir(parents=True, exist_ok=True)
        (Path(local) / "sweep.json").write_text(json.dumps(
            {"points": [{"name": "r_gp", "pool": 72.0, "pool_se": 1.0}]}))
        (Path(local) / "per_round.parquet").write_text("x")
    monkeypatch.setattr(rv.local_cluster, "fetch", fetch)
    monkeypatch.setattr(rv, "reference_score", lambda per_round, metric, name: (60.0, 2.0))


def test_reevaluate_resumes_with_references(tmp_path, monkeypatch):
    """--resume with --references: a finished reference slice (its score
    saved) is read, the rest run; the references' rows come out whole."""
    import types
    final = {"seed": 1000, "n_episodes": 2000, "episode_batch_size": 1000,
             "managers": {"ah": {"type": "ah"}, "r_gp": {"type": "rule_based"}},
             "pairings": [{"name": "x", "group_0": "r_gp", "group_1": "ah"}]}
    out = tmp_path / "out"
    args = types.SimpleNamespace(seed=100000, code=None, references_only=False,
                                 resume=True, out=str(out))
    run = rv.re.sub(r"[^A-Za-z0-9.-]", "-", out.resolve().name)
    done = out / "slices" / f"ref-{run}-zero_r00"
    done.mkdir(parents=True)
    (done / "score.json").write_text(json.dumps([61.0, 2.0]))
    submitted = []
    _fake_pool(monkeypatch, tmp_path, submitted)
    refs = {"zero": {"type": "dummy", "constant_punishment": 0}}
    results, ref_rows = rv.run_slices(args, {"r": ({}, final, "r_gp")}, 2, out,
                                      {}, {}, refs)
    assert {name for name, _ in submitted} == {f"ref-{run}-zero_r01", "r_r00", "r_r01"}
    assert ref_rows["zero"]["slices"] == 2 and ref_rows["zero"]["episodes"] == 4000
    assert ref_rows["zero"]["score"] == pytest.approx(60.5)
    # the new reference slice's score is kept for a later --resume
    assert json.loads((out / "slices" / f"ref-{run}-zero_r01" / "score.json").read_text()) \
        == [60.0, 2.0]


def test_reevaluate_refuses_slices_of_another_seed(tmp_path, monkeypatch):
    import types
    out = tmp_path / "out"
    (out / "slices" / "r_r00").mkdir(parents=True)
    args = types.SimpleNamespace(seed=100000, code=None, code_id="headsha")
    rv.check_resume(args, out, 15)
    rv.check_resume(args, out, 20)  # another slice count: the slices still fit
    with pytest.raises(SystemExit, match="seed"):
        rv.check_resume(types.SimpleNamespace(seed=5, code=None, code_id="headsha"),
                        out, 15)
    with pytest.raises(SystemExit, match="commit"):
        rv.check_resume(types.SimpleNamespace(seed=100000, code=None, code_id="othersha"),
                        out, 15)


def test_reevaluate_zero_shot_reports_the_selected_rule_only():
    rows = [{"generation": 1, "lineage": s, "stem": s, "recorded": r, "recorded_se": 1,
             "reevaluated": r - 1, "reevaluated_se": 0.3} for s, r in (("a", 70.0),
                                                                     ("b", 71.0))]
    points = rv.curve(rows, {"a": [(69.0, 1)] * 3, "b": [(70.0, 1)] * 3})
    text = rv.report(points, rv.selected(rows, points))
    assert text == "selected: b, recorded 71.00, re-evaluated 70.00 +- 0.30"


def test_reevaluate_without_a_first_generation_final():
    rows = [{"generation": 1, "lineage": "a", "stem": "a", "recorded": None,
             "recorded_se": None, "reevaluated": None, "reevaluated_se": None},
            {"generation": 2, "lineage": "a", "stem": "a-v2", "recorded": 71.0,
             "recorded_se": 1, "reevaluated": 70.0, "reevaluated_se": 0.3}]
    points = rv.curve(rows, {"a-v2": [(70.0, 1)] * 4})
    assert points[0]["best_so_far"] is None and points[1]["gain_vs_first"] is None
    chosen = rv.selected(rows, points)
    assert chosen["stem"] == "a-v2"
    text = rv.report(points, chosen)
    assert "gen 1: None" in text and "over generation 1" not in text
    assert text.endswith("selected: a-v2, re-evaluated 70.00 +- 0.30")
