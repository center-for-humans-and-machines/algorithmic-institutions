"""The handover path is untouched: a default Claude instance on the Raven
backend runs the pipeline as at the handover (commit 324293f1).

Each tree's own pipeline.py, agent_runner.py and cluster_proxy.py run one
version from export to final fetch in a subprocess, stubbed at the
boundaries: the spawner's HTTP API (agent_runner._request), the command
server (cluster_proxy's public calls), git and the scripts the pipeline runs
(Version.sh), export_instance and the Claude plan's usage. The test compares
what each tree did there: the requests and commands in order, with their
arguments, the files written under PF_RUNS, the version's state and its log
(timestamps aside).

What it cannot show: what the stubbed parts do themselves (export_instance.py,
generate_sim_config.py, check_instance.sh, new_instance.sh: their changes are
package B's and are compared there), the spawner's and the command server's
answers to other inputs than these, the paths not taken here (a resume, a
rerun sim; a failed attempt is the second test) and campaign.py
(test_campaign.py checks a Claude campaign's state and summary).
"""

import json
import os
import subprocess
import sys
import tarfile
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HANDOVER = "324293f1"

DRIVER = r'''
import contextlib, json, os, subprocess, sys, time
from pathlib import Path

tree, runs, writes = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "rule"
sys.path.insert(0, str(tree / "scripts/policy_finder"))
import agent_runner, cluster_proxy, export_instance, usage  # noqa: E402
import pipeline  # noqa: E402

calls = []


def norm(x):
    x = str(x)
    for path, name in ((tree.resolve(), "<MAIN>"), (tree, "<MAIN>"),
                       (runs.resolve(), "<RUNS>"), (runs, "<RUNS>")):
        x = x.replace(str(path), name)
    return x


def note(*what):
    calls.append([norm(w) if not isinstance(w, (dict, list)) else
                  json.loads(norm(json.dumps(w))) for w in what])


def request(method, path, body=None, timeout=120, **kw):
    note("spawner", method, path, body or {})
    if method == "POST":  # the agent writes its rule into its export (or not)
        if writes:
            rule = runs / "exports/pf-h/configs/managers/rule_based/pf-h.yml"
            rule.parent.mkdir(parents=True, exist_ok=True)
            rule.write_text("params: {}\n")
        return {"id": "run-1"}
    if path.endswith("/logs?tail=5000"):
        return {"stdout": json.dumps({"result": "the report", "total_cost_usd": 1.5,
                                      "is_error": False}), "stderr": ""}
    return {"status": "succeeded", "exit_code": 0, "started_at": "t0",
            "finished_at": "t1", "home_host_path": "/h"}


agent_runner._request = request
agent_runner.slot = lambda *a, **k: contextlib.nullcontext(0)
usage.gate = lambda **k: {}
usage.describe = lambda g: "ok"
usage.limited = lambda *a: []
export_instance.build = lambda *a: note("build")
export_instance.collect = lambda *a: note("collect") or []
export_instance.remove = lambda *a: note("remove")
cluster_proxy.snapshot = lambda commit: note("snapshot", commit) or "a" * 40
cluster_proxy.validate_rule = lambda *a: note("validate_rule", *a) or (True, "Valid")
jobs = iter(range(1, 100))
cluster_proxy.submit = lambda config, sha, run_group=None: (
    note("submit", config, sha, run_group) or f"job-{next(jobs)}")
cluster_proxy.wait = lambda ids: note("wait", ids)


def fetch(sha, remote, local, key):
    note("fetch", sha, remote, local, key)
    Path(local).mkdir(parents=True, exist_ok=True)
    point = {"name": "pf-h_gp", "pool": 70.0, "pool_se": 1.0, "members": 6,
             "params": {"a": 1}}
    (Path(local) / "sweep.json").write_text(json.dumps(
        {"points": [point], "best_name": "pf-h_gp", "best_of_n_name": "pf-h_gp",
         "n_points": 6}))
    return 1000


cluster_proxy.fetch = fetch
time.sleep = lambda s: None


def sh(self, *args, cwd=None, env=None, check=True):
    note("sh", *args)
    out = "c0ffee\n" if "rev-parse" in args else ""
    code = 1 if args[-2:] == ("--cached", "--quiet") else 0
    return subprocess.CompletedProcess(args, code, out, "")


pipeline.Version.sh = sh
wt = runs / "worktrees/pf-h"
(wt / ".claude").mkdir(parents=True)
(wt / ".claude/policy_finder.json").write_text(json.dumps(
    {"name": "pf-h", "rule_name": "pf-h", "version": 1, "min_params": 1,
     "max_params": 5, "python": "python3", "sobol_points": 256}))
(wt / "configs/managers/rule_based").mkdir(parents=True)
(wt / "configs/managers/rule_based/pf-h.yml").write_text("params: {}\n")
state = pipeline.Version("pf-h").run()
state.pop("times", None)
files = sorted(str(p.relative_to(runs)) for p in runs.rglob("*") if p.is_file())
log = [line.split("] ", 1)[1] for line in
       (runs / "worktrees/pf-h.pipeline.log").read_text().splitlines() if "] " in line]
print(json.dumps({"calls": calls, "state": json.loads(norm(json.dumps(state))),
                  "files": files, "log": [norm(x) for x in log]}))
'''


def handover_tree(tmp_path):
    """The handover's scripts/policy_finder, from git. Without the commit
    (a shallow clone) the test fails: a skip would pass the comparison
    unseen."""
    try:
        data = subprocess.run(["git", "-C", str(ROOT), "archive", HANDOVER,
                               "scripts/policy_finder"], capture_output=True,
                              check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.fail(f"commit {HANDOVER} (the handover) is not in this clone: fetch it"
                    f" (git fetch --unshallow, or git fetch origin {HANDOVER})")
    tree = tmp_path / "handover"
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(tree)
    return tree


def run(tree, runs, agent="rule"):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PF_", "OPENROUTER"))}
    env.update(PF_RUNS=str(runs), PF_SPAWNER_STATE=str(runs / "spawner"))
    result = subprocess.run([sys.executable, "-c", DRIVER, str(tree), str(runs), agent],
                            capture_output=True, text=True, env=env, cwd=tree)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.splitlines()[-1])


def test_a_claude_version_on_raven_runs_as_at_the_handover(tmp_path):
    old = run(handover_tree(tmp_path), tmp_path / "old")
    new = run(ROOT, tmp_path / "new")
    assert new["state"]["status"] == "scored"
    for key in ("calls", "files", "log", "state"):
        assert new[key] == old[key], key


def test_a_claude_version_whose_agent_fails_fails_as_at_the_handover(tmp_path):
    # no rule written: two attempts, then the version fails, as at 324293f1
    old = run(handover_tree(tmp_path), tmp_path / "old", agent="none")
    new = run(ROOT, tmp_path / "new", agent="none")
    assert new["state"]["status"] == "failed"
    assert new["state"]["error"].startswith("the agent failed 2 times")
    assert len(new["state"]["data"]["agent_runs"]) == 2
    for key in ("calls", "files", "log", "state"):
        assert new[key] == old[key], key


def test_the_claude_agent_definitions_are_the_handovers():
    """.claude/agents/ is byte-identical to 324293f1's: the open-weight path
    has its own prompts (scripts/policy_finder/prompts/)."""
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", "--stat", HANDOVER, "--",
                           ".claude/agents"], capture_output=True, text=True)
    if diff.returncode != 0:
        pytest.fail(f"commit {HANDOVER} (the handover) is not in this clone: {diff.stderr}")
    untracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others",
                                "--exclude-standard", ".claude/agents"],
                               capture_output=True, text=True).stdout
    assert diff.stdout == "" and untracked == ""
