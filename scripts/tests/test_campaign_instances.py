"""campaign.py starts the instances of an open-weight campaign concurrently
with the real new_instance.sh, in a clone of this repository: their git
set-up is serialised (concurrent sparse-checkouts collide on .git/config),
and a first version a killed run left half made is cleaned up."""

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
def clone(tmp_path, monkeypatch):
    branch = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    repo = tmp_path / "repo"
    if subprocess.run(["git", "clone", "-q", "--shared", "-b", branch, str(ROOT),
                       str(repo)], capture_output=True).returncode != 0:
        pytest.skip("this checkout's branch cannot be cloned")
    # the pipeline is not run: new_instance.sh execs it last
    stub = tmp_path / "py"
    stub.write_text(f'#!/bin/sh\ncase "$1" in *pipeline.py) exit 0;; esac\n'
                    f'exec {sys.executable} "$@"\n')
    stub.chmod(0o755)
    for key in list(os.environ):
        if key.startswith("PF_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PF_PYTHON", str(stub))
    monkeypatch.setenv("PF_BASE", branch)
    monkeypatch.setenv("PF_LLM_MODEL", "m/m")
    spec = importlib.util.spec_from_file_location(
        "campaign_clone", repo / "scripts/policy_finder/campaign.py")
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    camp = tmp_path / "zero.yml"
    camp.write_text(json.dumps({
        "prefix": "pfrace", "setting": "exp2", "mode": "free", "n_fresh": 6,
        "generations": 0, "top_k": 6, "parallel": 6, "harness": "opencode",
        "model": "m/m", "base_url": "{env:PF_LLM_BASE_URL}", "sobol_points": 16}))
    return repo, cm.Campaign(camp, pf_runs=tmp_path / "runs")


def branches(repo):
    out = subprocess.run(["git", "-C", str(repo), "branch", "--list", "policy-finder/*"],
                         capture_output=True, text=True).stdout
    return sorted(line.strip(" *+") for line in out.splitlines())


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
    assert branches(repo) == sorted(f"policy-finder/{n}" for n in names)


def test_a_half_made_first_version_is_removed_and_made_again(clone):
    repo, campaign = clone
    name = campaign.lineages()[0]
    # a killed new_instance.sh: its branch and worktree, no instance file
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b",
                    f"policy-finder/{name}", str(campaign.wt_root / name)], check=True)
    out = campaign.wt_root / f"{name}.campaign.out"
    assert campaign.execute(campaign.start_command(name, 1), out) == 0, out.read_text()
    assert campaign.conf(name)["version"] == 1


def test_a_branch_with_commits_of_its_own_is_never_removed(clone):
    # another run's instance (another PF_RUNS): its branch holds a result
    repo, campaign = clone
    name = campaign.lineages()[0]
    other = repo.parent / "other-run"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b",
                    f"policy-finder/{name}", str(other)], check=True)
    (other / "result.txt").write_text("a committed result\n")
    subprocess.run(["git", "-C", str(other), "add", "result.txt"], check=True)
    subprocess.run(["git", "-C", str(other), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-qm", "result"], check=True)
    out = campaign.wt_root / f"{name}.campaign.out"
    campaign.wt_root.mkdir(parents=True, exist_ok=True)
    with pytest.raises(Exception, match=f"policy-finder/{name} exists with commits"):
        campaign.execute(campaign.start_command(name, 1), out)
    assert f"policy-finder/{name}" in branches(repo)


def test_the_set_up_lock_is_node_local_when_pf_locks_is_set(clone, monkeypatch, tmp_path):
    repo, campaign = clone
    monkeypatch.setenv("PF_LOCKS", str(tmp_path / "shm"))
    with campaign.instance_lock():
        assert (tmp_path / "shm/.new_instance.lock").exists()
