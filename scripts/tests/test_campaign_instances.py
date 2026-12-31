"""campaign.py starts the instances of an open-weight campaign concurrently
with the real new_instance.sh, in a copy of this checkout: their set-up (the
run folder's code, each working folder) is serialised, no git branch is
made, and a first version a killed run left half made is cleaned up."""

import contextlib
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def clone(tmp_path, monkeypatch, working_copy):
    repo = working_copy
    # the pipeline is not run: new_instance.sh execs it last
    stub = tmp_path / "py"
    stub.write_text(f'#!/bin/sh\ncase "$1" in *pipeline.py) exit 0;; esac\n'
                    f'exec {sys.executable} "$@"\n')
    stub.chmod(0o755)
    for key in list(os.environ):
        if key.startswith("PF_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PF_PYTHON", str(stub))
    monkeypatch.setenv("PF_LLM_MODEL", "m/m")
    spec = importlib.util.spec_from_file_location(
        "campaign_clone", repo / "scripts/policy_finder/campaign.py")
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    camp = tmp_path / "zero.yml"
    camp.write_text(json.dumps({
        "prefix": "pfrace", "setting": "exp2", "mode": "free", "n_fresh": 6,
        "generations": 0, "parallel": 6, "harness": "opencode",
        "model": "m/m", "base_url": "{env:PF_LLM_BASE_URL}", "sobol_points": 16}))
    return repo, cm.Campaign(camp, pf_runs=tmp_path / "runs")


def branches(repo):
    out = subprocess.run(["git", "-C", str(repo), "branch", "--list", "policy-finder/*"],
                         capture_output=True, text=True).stdout
    return sorted(line.strip(" *+") for line in out.splitlines())


def worktrees(repo):
    out = subprocess.run(["git", "-C", str(repo), "worktree", "list", "--porcelain"],
                         capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.startswith("worktree ")]


def start_all(campaign):
    names = campaign.lineages()

    def start(name):
        out = campaign.wt_root / f"{name}.campaign.out"
        return campaign.execute(campaign.start_command(name, 1), out)
    campaign.wt_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(names)) as pool:
        return names, list(pool.map(start, names))


def test_instances_started_at_once_all_come_up(clone):
    repo, campaign = clone
    # the set-ups do not overlap (on local disks they rarely collide anyway;
    # on DAIS's GPFS two collided in package B's check)
    lock, active, most = campaign.instance_lock, [0], [0]

    @contextlib.contextmanager
    def counted():
        with lock():
            active[0] += 1
            most[0] = max(most[0], active[0])
            try:
                yield
            finally:
                active[0] -= 1
    campaign.instance_lock = counted
    names, codes = start_all(campaign)
    assert most[0] == 1
    logs = {n: (campaign.wt_root / f"{n}.campaign.out").read_text() for n in names}
    assert codes == [0] * len(names), logs
    assert all(campaign.conf(n)["version"] == 1 for n in names)
    # plain working folders of the run's code, no branch, no git worktree
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    manifest = json.loads((campaign.pf_runs / "manifest.json").read_text())
    assert manifest["commit"] == head
    assert branches(repo) == [] and len(worktrees(repo)) == 1
    for n in names:
        wt = campaign.wt_root / n
        assert not (wt / ".git").exists() and (wt / "src/aimanager").is_dir()
        assert not (wt / "CLAUDE.md").exists() and not (wt / "infra").exists()
        assert (wt / "scripts/policy_finder/run_store.py").read_bytes() == (
            repo / "scripts/policy_finder/run_store.py").read_bytes()


def test_a_half_made_first_version_is_removed_and_made_again(clone):
    repo, campaign = clone
    name = campaign.lineages()[0]
    # a killed new_instance.sh: a working folder, no instance file
    (campaign.wt_root / name / "src").mkdir(parents=True)
    (campaign.wt_root / name / "src/partial.py").write_text("")
    out = campaign.wt_root / f"{name}.campaign.out"
    assert campaign.execute(campaign.start_command(name, 1), out) == 0, out.read_text()
    assert campaign.conf(name)["version"] == 1
    assert not (campaign.wt_root / name / "src/partial.py").exists()


def test_a_chain_with_recorded_versions_is_never_removed(clone):
    # its working folder lost its instance file, but the run holds its record
    repo, campaign = clone
    name = campaign.lineages()[0]
    recorded = campaign.pf_runs / "chains" / name / "versions" / name
    recorded.mkdir(parents=True)
    (recorded / "manifest.json").write_text("{}\n")
    (campaign.wt_root / name).mkdir(parents=True)
    out = campaign.wt_root / f"{name}.campaign.out"
    with pytest.raises(Exception, match="holds recorded versions"):
        campaign.execute(campaign.start_command(name, 1), out)
    assert (campaign.wt_root / name).is_dir()


def test_the_next_version_iterates_in_the_working_folder(clone):
    """--iterate-on: refused while the folder holds unrecorded changes or the
    version has no final run; --after-failure restores the recorded state."""
    repo, campaign = clone
    name = "pfiter-1"
    wt = campaign.wt_root / name
    script = repo / "scripts/policy_finder/new_instance.sh"
    env = {**os.environ, **campaign.env()}

    def iterate(*extra):
        return subprocess.run([str(script), "--iterate-on", name, *extra],
                              capture_output=True, text=True, env=env)
    first = subprocess.run([str(script), name, "--mode", "single_idea", "--model", "m/m",
                            "--base-url", "http://x", "--sobol-points", "16"],
                           capture_output=True, text=True, env=env)
    assert first.returncode == 0, first.stderr
    result = iterate()
    assert result.returncode == 1 and "has no final run" in result.stderr
    (campaign.wt_root / f"{name}.state.json").write_text('{"status": "failed"}\n')
    (wt / "src/aimanager/__init__.py").write_text("# the failed version's\n")
    (wt / "stray.txt").write_text("")
    result = iterate("--after-failure")
    assert result.returncode == 0, result.stderr
    assert campaign.conf(name)["version"] == 2
    assert not (wt / "stray.txt").exists()
    assert (wt / "src/aimanager/__init__.py").read_bytes() == (
        campaign.pf_runs / "code/src/aimanager/__init__.py").read_bytes()
    # version 2 has a final run but the folder holds an unrecorded file
    final = wt / f"plots/simulation/policy_finder/{name}-v2_sweep/final/sweep.json"
    final.parent.mkdir(parents=True)
    final.write_text("{}\n")
    result = iterate()
    assert result.returncode == 1 and "unrecorded changes" in result.stderr


def test_the_set_up_lock_is_node_local_when_pf_locks_is_set(clone, monkeypatch, tmp_path):
    repo, campaign = clone
    monkeypatch.setenv("PF_LOCKS", str(tmp_path / "shm"))
    with campaign.instance_lock():
        assert (tmp_path / "shm/.new_instance.lock").exists()
