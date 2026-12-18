"""Tests for scripts/policy_finder/run_store.py: the run folder that replaces
git for the policy finder's runs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "policy_finder"
sys.path.insert(0, str(HERE))
import run_store as rs  # noqa: E402

NAME = "pf-x"
RULE = f"configs/managers/rule_based/{NAME}.yml"
NOTES = f"notes/policy_finder/{NAME}.md"
SCRIPTS = f"scripts/policy_finder/{NAME}"
SWEEP = f"plots/simulation/policy_finder/{NAME}_sweep"
CONFIG = f"configs/simulation/policy_finder/{NAME}_sweep.yml"


def patterns():
    return rs.parse_patterns((HERE / "instance_paths").read_text())


@pytest.mark.parametrize(
    "path, inside",
    [
        ("pyproject.toml", True),
        (".gitignore", True),
        ("README.md", False),
        ("CLAUDE.md", False),
        (".claude/agents/policy-finder.md", True),
        ("src/aimanager/manager/rule.py", True),
        ("configs/managers/rule_based/levin_sigmoid.yml", True),
        ("scripts/policy_finder/pipeline.py", True),
        ("scripts/data_analysis/evaluation_sweep.py", False),
        ("artifacts/baselines/x.joblib", True),
        ("experiments/2group_8agent_50ep.csv", True),
        ("docs/reports/basics.md", True),
        ("docs/reports/basics_exp1.md", True),
        ("docs/reports/other.md", False),
        ("docs/plans/repo-restructure.md", False),
        (
            "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/per_round.parquet",
            True,
        ),
        ("plots/simulation/29_EXP1_reference/a.jpg", True),
        ("plots/simulation/24_LEVIN_x/a.jpg", False),
        ("plots/simulation/policy_finder/pf-1_sweep/sweep.json", True),
        ("notes/policy_finder/pf-1.md", True),
        ("notes/evaluation_metric_defs.md", False),
        ("infra/dais/common.sh", False),
    ],
)
def test_instance_paths_as_the_sparse_checkout_had_them(path, inside):
    assert rs.included(patterns(), path) == inside


def test_the_matcher_refuses_syntax_it_does_not_know():
    for line in ("src/", "/a/**/b", "!x"):
        with pytest.raises(ValueError):
            rs.parse_patterns(line)
    # later lines win; a folder pattern applies to the files below it
    pats = rs.parse_patterns("/a/\n!/a/b/\n/a/b/c.txt\n")
    assert rs.included(pats, "a/x") and not rs.included(pats, "a/b/x")
    assert rs.included(pats, "a/b/c.txt") and not rs.included(pats, "a")


def git(cwd, *args):
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A checkout with the real instance_paths, its run folder and a chain."""
    main = tmp_path / "main"
    files = {
        "scripts/policy_finder/instance_paths": (HERE / "instance_paths").read_text(),
        "pyproject.toml": "[x]\n",
        "README.md": "readme\n",
        "src/aimanager/sim.py": "x = 1\n",
        "scripts/data_analysis/a.py": "",
        "docs/reports/basics.md": "rules\n",
        "docs/reports/other.md": "",
        "configs/managers/rule_based/.gitkeep": "",
        "configs/managers/rule_based/levin.yml": "params: {}\n",
    }
    for rel, text in files.items():
        (main / rel).parent.mkdir(parents=True, exist_ok=True)
        (main / rel).write_text(text)
    git(tmp_path, "init", "-q", str(main))
    git(main, "add", "-A")
    git(main, "commit", "-qm", "base")
    for key in list(os.environ):
        if key.startswith("PF_"):
            monkeypatch.delenv(key)
    run = tmp_path / "run"
    rs.init(run, main)
    wt = rs.new_chain(run, NAME)
    (wt / ".claude").mkdir()
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps({"name": NAME, "version": 1, "rule_name": NAME, "model": "m/m"})
    )
    return run, wt, main


def write(wt, rel, text):
    (wt / rel).parent.mkdir(parents=True, exist_ok=True)
    (wt / rel).write_text(text)


def test_init_and_a_new_chain(run, capsys):
    run, wt, main = run
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["commit"] == git(main, "rev-parse", "HEAD").strip()
    assert manifest["clean"] is True and manifest["host"]
    assert sorted(rs.walk_files(wt)) == sorted(
        [
            ".claude/policy_finder.json",
            "configs/managers/rule_based/.gitkeep",
            "configs/managers/rule_based/levin.yml",
            "docs/reports/basics.md",
            "pyproject.toml",
            "scripts/policy_finder/instance_paths",
            "src/aimanager/sim.py",
        ]
    )
    assert not os.path.samefile(wt / "pyproject.toml", run / "code/pyproject.toml")
    # a later call on another commit keeps the run's code, and says so
    write(main, "pyproject.toml", "[y]\n")
    git(main, "commit", "-qam", "next")
    assert rs.init(run, main)["commit"] == manifest["commit"]
    assert "the run keeps its code" in capsys.readouterr().err
    assert (run / "code/pyproject.toml").read_text() == "[x]\n"
    with pytest.raises(rs.RunStoreError, match="already exists"):
        rs.new_chain(run, NAME)


def test_record_changed_restore_round_trip(run):
    run, wt, _ = run
    assert rs.changed(run, NAME) == []
    write(wt, RULE, "rule\n")
    write(wt, NOTES, "notes\n")
    write(wt, f"{SCRIPTS}/a.py", "a\n")
    write(wt, f"{SCRIPTS}/out.csv", "data\n")  # ignored, as git ignored it
    write(wt, "src/aimanager/sim.py", "x = 2\n")
    (wt / "docs/reports/basics.md").unlink()
    assert rs.changed(run, NAME) == [
        ("new", RULE),
        ("deleted", "docs/reports/basics.md"),
        ("new", NOTES),
        ("new", f"{SCRIPTS}/a.py"),
        ("modified", "src/aimanager/sim.py"),
    ]
    first = rs.record(run, NAME, NAME, [RULE, NOTES, SCRIPTS])
    assert rs.record(run, NAME, NAME, [RULE, NOTES, SCRIPTS]) == first  # stable
    version = run / f"chains/{NAME}/versions/{NAME}"
    assert (version / f"rule/{NAME}.yml").read_text() == "rule\n"
    assert (version / f"notes/{NAME}.md").read_text() == "notes\n"
    assert (version / "scripts/a.py").read_text() == "a\n"
    assert not (version / "scripts/out.csv").exists()
    index = json.loads((run / f"chains/{NAME}/index.json").read_text())["files"]
    assert index[RULE]["version"] == NAME and index[RULE]["sha256"] == rs.sha256(
        wt / RULE
    )
    assert rs.changed(run, NAME) == [
        ("deleted", "docs/reports/basics.md"),
        ("modified", "src/aimanager/sim.py"),
    ]
    # an attempt's files, and other changes, back as recorded
    write(wt, RULE, "the attempt's\n")
    write(wt, f"{SCRIPTS}/new.py", "")
    rs.restore(run, NAME, [RULE, SCRIPTS])
    assert (wt / RULE).read_text() == "rule\n"
    assert sorted(os.listdir(wt / SCRIPTS)) == ["a.py"]  # also the ignored csv
    write(wt, "stray.txt", "")
    rs.restore(run, NAME)  # the whole folder; ignored files stay
    assert rs.changed(run, NAME) == []
    assert (wt / ".claude/policy_finder.json").exists() and not (
        wt / "stray.txt"
    ).exists()
    # a new working folder from the run holds what the chain recorded
    rs.new_chain(run, NAME, wt=run / "elsewhere")
    assert (run / f"elsewhere/{RULE}").read_text() == "rule\n"


def test_a_recorded_file_is_not_rewritten(run):
    run, wt, _ = run
    write(wt, RULE, "rule\n")
    write(wt, f"{SCRIPTS}/a.py", "a\n")
    write(wt, f"{SWEEP}/sweep.json", "{}\n")
    write(wt, f"{SWEEP}/per_round.parquet", "big\n")
    rs.record(run, NAME, NAME, [RULE, SCRIPTS, SWEEP])
    assert "per_round" not in str(rs.version_files(run, NAME, NAME))
    # a running version may record its own files again (a step redone)
    write(wt, RULE, "rule, again\n")
    rs.record(run, NAME, NAME, [RULE])
    # a finished one may not
    vman = run / f"chains/{NAME}/versions/{NAME}/manifest.json"
    rs.write_json(vman, {**rs.read_json(vman), "status": "scored"})
    for rel in (RULE, f"{SWEEP}/sweep.json"):
        write(wt, rel, "changed\n")
        with pytest.raises(rs.RunStoreError, match="not rewritten"):
            rs.record(run, NAME, NAME, [rel])
        rs.restore(run, NAME, [rel])
    # version 2: the shared scripts folder changes; it may drop a file
    write(wt, f"{SCRIPTS}/a.py", "a2\n")
    write(wt, f"{SCRIPTS}/b.py", "b\n")
    rs.record(run, NAME, f"{NAME}-v2", [SCRIPTS])
    (wt / f"{SCRIPTS}/b.py").unlink()
    rs.record(run, NAME, f"{NAME}-v2", [SCRIPTS])
    v2 = run / f"chains/{NAME}/versions/{NAME}-v2"
    assert sorted(os.listdir(v2 / "scripts")) == ["a.py"]
    assert (run / f"chains/{NAME}/versions/{NAME}/scripts/a.py").read_text() == "a\n"
    # the sweep gains final/, and --score-final rewrites the final sweep.json
    write(wt, f"{SWEEP}/final/sweep.json", "raw\n")
    rs.record(run, NAME, NAME, [f"{SWEEP}/final"])
    write(wt, f"{SWEEP}/final/sweep.json", "scored\n")
    rs.record(run, NAME, NAME, [f"{SWEEP}/final"])
    assert (
        run / f"chains/{NAME}/versions/{NAME}/sims/sweep/final/sweep.json"
    ).read_text() == "scored\n"
    # only a version's own files are recorded
    write(wt, "src/aimanager/sim.py", "x = 3\n")
    with pytest.raises(rs.RunStoreError, match="not a file"):
        rs.record(run, NAME, NAME, ["src/aimanager/sim.py"])
    with pytest.raises(rs.RunStoreError, match="not a file"):
        rs.record(run, NAME, f"{NAME}-v2", [RULE])


def test_parquet_is_archived_only_when_asked(run, monkeypatch):
    run, wt, _ = run
    write(wt, f"{SWEEP}/per_round.parquet", "big\n")
    write(wt, f"{SWEEP}/sweep.json", "{}\n")
    monkeypatch.setenv("PF_ARCHIVE_PARQUET", "1")
    rs.record(run, NAME, NAME, [SWEEP])
    assert f"{SWEEP}/per_round.parquet" in rs.version_files(run, NAME, NAME)


def test_the_record_id_is_the_snapshot_id(run):
    run, wt, _ = run
    write(wt, RULE, "rule\n")
    write(wt, CONFIG, "managers: {}\n")
    first = rs.record(run, NAME, NAME, [RULE, CONFIG])
    code, commit, files = rs.snapshot_source(run, NAME)
    assert code == run / "code" and sorted(files) == sorted([CONFIG, RULE])
    hashes = {rel: rs.sha256(path) for rel, path in files.items()}
    assert rs.snapshot_id(commit, hashes) == first
    # the same files in any order, the same id; another file, another id
    assert rs.snapshot_id(commit, dict(reversed(list(hashes.items())))) == first
    write(wt, f"{SWEEP}/sweep.json", "{}\n")
    assert rs.record(run, NAME, NAME, [SWEEP]) != first
    assert rs.snapshot_id("other", hashes) != first


def test_archive_version_layout(run):
    run, wt, _ = run
    root = wt.parent
    write(wt, RULE, "rule\n")
    write(wt, NOTES, "notes\n")
    write(wt, CONFIG, "managers: {}\n")
    write(wt, f"{SWEEP}/sweep.json", "{}\n")
    write(wt, f"{SWEEP}/final/sweep.json", "{}\n")
    rs.record(run, NAME, NAME, [RULE, NOTES, CONFIG, SWEEP])
    score = {"pool": 70.0}
    (root / f"{NAME}.state.json").write_text(
        json.dumps({"status": "scored", "data": {"score": score}})
    )
    (root / f"{NAME}.pipeline.log").write_text("log\n")
    (root / f"{NAME}.report.md").write_text("report\n")
    write(root, f"{NAME}.transcripts/apt-1/session.json", "{}\n")
    for _ in range(2):  # safe to call again
        vdir = rs.archive_version(run, NAME, NAME)
    assert sorted(rs.walk_files(vdir)) == [
        "instance.json",
        "manifest.json",
        f"notes/{NAME}.md",
        "pipeline.log",
        "report.md",
        f"rule/{NAME}.yml",
        f"sims/configs/{NAME}_sweep.yml",
        "sims/sweep/final/sweep.json",
        "sims/sweep/sweep.json",
        "state.json",
        "traces/apt-1/session.json",
    ]
    manifest = json.loads((vdir / "manifest.json").read_text())
    assert {
        k: manifest[k]
        for k in (
            "name",
            "version",
            "parent",
            "mode",
            "setting",
            "model",
            "status",
            "score",
        )
    } == {
        "name": NAME,
        "version": 1,
        "parent": None,
        "mode": "free",
        "setting": "exp2",
        "model": "m/m",
        "status": "scored",
        "score": score,
    }
    assert manifest["files"][RULE] == {
        "sha256": rs.sha256(wt / RULE),
        "path": f"rule/{NAME}.yml",
    }
    # a later version: its parent is the base version, else the one before
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps(
            {
                "name": NAME,
                "version": 3,
                "rule_name": f"{NAME}-v3",
                "mode": "single_idea",
                "base_version": NAME,
            }
        )
    )
    v3 = json.loads(
        (rs.archive_version(run, NAME, f"{NAME}-v3") / "manifest.json").read_text()
    )
    assert v3["parent"] == NAME and v3["version"] == 3 and v3["status"] is None
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps({"name": NAME, "version": 2, "rule_name": f"{NAME}-v2"})
    )
    v2 = json.loads(
        (rs.archive_version(run, NAME, f"{NAME}-v2") / "manifest.json").read_text()
    )
    assert v2["parent"] == NAME
    # an earlier version keeps its own instance file
    assert json.loads((vdir / "instance.json").read_text())["version"] == 1


def test_sync_commands_and_a_failed_upload(run, monkeypatch):
    run, wt, _ = run
    write(wt, RULE, "rule\n")
    rs.record(run, NAME, NAME, [RULE])
    rs.archive_version(run, NAME, NAME)
    (run / "campaign").mkdir()
    uri = "s3://bucket/policy_finder/runs/"
    aws = rs.sync_commands(run, uri, "aws", stem=NAME)
    dest = "s3://bucket/policy_finder/runs/run"
    assert aws == [
        ["aws", "s3", "cp", str(run / "manifest.json"), f"{dest}/manifest.json"],
        ["aws", "s3", "sync", str(run / "code"), f"{dest}/code"],
        [
            "aws",
            "s3",
            "sync",
            str(run / f"chains/{NAME}/versions/{NAME}"),
            f"{dest}/chains/{NAME}/versions/{NAME}",
        ],
        [
            "aws",
            "s3",
            "cp",
            str(run / f"chains/{NAME}/index.json"),
            f"{dest}/chains/{NAME}/index.json",
        ],
    ]
    whole = rs.sync_commands(run, uri, "s3cmd")
    assert ["s3cmd", "sync", f"{run / 'campaign'}/", f"{dest}/campaign/"] in whole
    assert [
        "s3cmd",
        "sync",
        f"{run / 'chains' / NAME / 'versions'}/",
        f"{dest}/chains/{NAME}/versions/",
    ] in whole
    assert [
        "s3cmd",
        "put",
        str(run / "manifest.json"),
        f"{dest}/manifest.json",
    ] in whole
    said = []
    assert rs.sync(run, NAME, log=said.append) is False  # no PF_S3_URI
    assert "nothing uploaded" in said[-1]
    monkeypatch.setenv("PF_S3_URI", uri)
    monkeypatch.setenv("PF_S3_TOOL", "aws")
    calls = []
    assert (
        rs.sync(run, NAME, log=said.append, runner=lambda c: calls.append(c) or (0, ""))
        is True
    )
    assert calls == aws
    assert rs.sync(run, NAME, log=said.append, runner=lambda c: (1, "denied")) is False
    assert "denied" in said[-1]

    def broken(command):
        raise OSError("no such tool")

    assert rs.sync(run, NAME, log=said.append, runner=broken) is False  # never raises
    monkeypatch.setenv("PF_S3_TOOL", "rclone")
    assert rs.sync(run, NAME, log=said.append) is False


def test_the_cli(run, tmp_path):
    run, wt, _ = run
    write(wt, RULE, "rule\n")
    script = str(HERE / "run_store.py")
    env = {**os.environ, "PF_WORKTREE_ROOT": str(wt.parent)}
    out = subprocess.run(
        [sys.executable, script, "changed", str(run), NAME],
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 0 and out.stdout == f"new {RULE}\n"
    out = subprocess.run(
        [
            sys.executable,
            script,
            "record",
            str(run),
            NAME,
            NAME,
            "src/aimanager/sim.py",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 1 and out.stderr.startswith("FAIL: ")
