"""Version.accept with the real check_instance.sh (the template, validate-rule)
on a real instance: a clone of this repository, the instance made by
new_instance.sh, its export by export_instance.py."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTES = """# {stem}

## Explorations
Read the human data.

## Findings
Contributions fall over the rounds.

## Rule
Never punish.

## Rationale
The seed.

## References
none
"""


@pytest.fixture
def version(tmp_path, monkeypatch):
    branch = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    repo = tmp_path / "repo"
    if subprocess.run(["git", "clone", "-q", "--shared", "-b", branch, str(ROOT),
                       str(repo)], capture_output=True).returncode != 0:
        pytest.skip("this checkout's branch cannot be cloned")
    stub = tmp_path / "py"  # new_instance.sh execs the pipeline last: not here
    stub.write_text(f'#!/bin/sh\ncase "$1" in *pipeline.py) exit 0;; esac\n'
                    f'exec {sys.executable} "$@"\n')
    stub.chmod(0o755)
    # validate-rule runs in the sim image on DAIS (infra/dais/sim_python.sh):
    # here the host's python stands in for it
    (repo / "infra/dais/sim_python.sh").write_text(
        f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    for key in list(os.environ):
        if key.startswith("PF_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PF_PYTHON", str(stub))
    monkeypatch.setenv("PF_BASE", branch)
    monkeypatch.setenv("PF_RUNS", str(tmp_path / "runs"))
    subprocess.run([str(repo / "scripts/policy_finder/new_instance.sh"), "pfacc-1",
                    "--model", "m/m", "--base-url", "http://x",
                    "--sobol-points", "16"], check=True, capture_output=True)
    spec = importlib.util.spec_from_file_location(
        "pipeline_clone", repo / "scripts/policy_finder/pipeline.py")
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    v = pl.Version("pfacc-1")
    # the agent data are not in git: a stand-in file per pattern (the check
    # does not read them)
    for pattern in pl.export_instance.SETTINGS["exp2"]["agent_data"]:
        stand_in = repo / pattern.replace("*", "stand_in")
        stand_in.parent.mkdir(parents=True, exist_ok=True)
        stand_in.write_text("stand-in\n")
    v.step_export()
    return v, repo


def write(v, notes):
    export = v.exports / v.stem
    (export / v.rule).write_text((ROOT / "scripts/policy_finder/seeds/single_idea.yml")
                                 .read_text())
    path = export / f"notes/policy_finder/{v.stem}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(notes)


def test_the_real_check_accepts_a_template_note_and_a_valid_rule(version):
    v, _ = version
    write(v, NOTES.format(stem=v.stem).encode())
    assert v.accept() == []
    assert (v.wt / f"notes/policy_finder/{v.stem}.md").exists()  # collected


def test_a_note_that_is_not_utf8_is_judged_by_its_template(version):
    v, _ = version
    broken = NOTES.format(stem=v.stem).encode().replace(b"Read the", b"\xff\xfe Read")
    # its template incomplete: rejected (a reason, not a crash of the check)
    write(v, broken.replace(b"## Rationale\nThe seed.\n", b""))
    assert any("Rationale" in reason for reason in v.accept())
    assert not (v.wt / v.rule).exists()  # the attempt's files left the worktree
    assert not (v.wt / f"notes/policy_finder/{v.stem}.md").exists()
    # complete: the undecodable bytes alone do not reject it
    write(v, broken)
    assert v.accept() == []


def test_a_note_without_the_template_is_rejected(version):
    v, _ = version
    write(v, NOTES.format(stem=v.stem).replace("## Rationale\nThe seed.\n", "").encode())
    assert any("Rationale" in reason for reason in v.accept())


@pytest.mark.parametrize("killed", ["export_and_manifest_gone", "export_half_removed"])
def test_collect_resumes_after_a_kill_while_the_export_is_removed(version, killed):
    v, _ = version
    write(v, NOTES.format(stem=v.stem).encode())
    assert v.accept() == []  # the accepted attempt's files are in the worktree
    export = v.exports / v.stem
    if killed == "export_and_manifest_gone":
        v.step_collect()  # the first run removed everything, then died unsaved
    else:
        import shutil
        shutil.rmtree(export / "configs")  # a kill halfway through the removal
    v.step_collect()  # the resume
    assert not export.exists()
    assert (v.wt / v.rule).exists() and (v.wt / f"notes/policy_finder/{v.stem}.md").exists()


def test_a_rule_that_fails_validation_records_validate_rules_reason(version):
    v, _ = version
    write(v, NOTES.format(stem=v.stem).encode())
    (v.exports / v.stem / v.rule).write_text(
        "params: {}\ncode: |\n  punishment = th.zeros_like(c[..., -1]\n")  # a syntax error
    reasons = v.accept()
    assert any("validate-rule" in r for r in reasons)
    assert any(r.startswith("SyntaxError:") for r in reasons), reasons
    # a reason validate-rule states itself: six parameters, above the bounds
    params = "".join(f"  p{i}: {{definition: d, type: float}}\n" for i in range(6))
    sweep = "".join(f"  p{i}: [0, 1]\n" for i in range(6))
    (v.exports / v.stem / v.rule).write_text(
        f"params:\n{params}sweep_config:\n{sweep}code: |\n"
        "  punishment = th.zeros_like(c[..., -1])\n")
    assert any(r.startswith("Invalid:") for r in v.accept())
