"""Tests for scripts/policy_finder/check_instance.sh (#236).

Each test builds a throwaway repo with a base branch and an instance worktree,
the layout new_instance.sh makes, and runs the check from the repo's copy.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[1] / "policy_finder/check_instance.sh"
NAME = "probe1"
RULE = f"configs/managers/rule_based/{NAME}.yml"
NOTES = f"notes/policy_finder/{NAME}.md"
NOTES_TEXT = """# probe1

## Explorations

1. Contributions by round.

## Key findings

1. They rise.

## Hypothesis

Punish early.

### Justification

Finding 1.
"""
RULE_TEXT = """params:
  a: {definition: punishment per point of shortfall, type: float}
sweep_config:
  a: [0, 2]
code: |
  punishment = a * (20 - c[..., -1])
"""


def git(cwd, *args):
    return subprocess.run(
        ["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path):
    main = tmp_path / "main"
    (main / "scripts/policy_finder").mkdir(parents=True)
    (main / "configs/managers/rule_based").mkdir(parents=True)
    (main / "configs/managers/rule_based/.gitkeep").write_text("")
    (main / "src.py").write_text("x = 1\n")
    (main / ".gitignore").write_text(".claude/policy_finder.json\n")
    shutil.copy(CHECK, main / "scripts/policy_finder/check_instance.sh")
    shutil.copy(CHECK.parent / "change_note.py", main / "scripts/policy_finder/change_note.py")
    git(tmp_path, "init", "-q", "-b", "main", str(main))
    git(main, "config", "user.email", "t@t")
    git(main, "config", "user.name", "t")
    git(main, "add", "-A")
    git(main, "commit", "-q", "-m", "base")
    wt = tmp_path / "worktrees" / NAME
    git(main, "worktree", "add", "-q", "-b", f"policy-finder/{NAME}", str(wt))
    (wt / ".claude").mkdir()
    # gitignored; the interpreter runs validate-rule
    config = {"python": sys.executable, "min_params": 1, "max_params": 4}
    (wt / ".claude/policy_finder.json").write_text(json.dumps(config))
    return main, wt


def check(main, *args):
    # the worktree root beside main, as PF_WORKTREE_ROOT names it (repo())
    env = {**os.environ, "PF_WORKTREE_ROOT": str(main.parent / "worktrees")}
    return subprocess.run(
        ["bash", str(main / "scripts/policy_finder/check_instance.sh"), NAME, *args],
        capture_output=True,
        text=True,
        env=env,
    )


def write_rule(wt, notes=NOTES_TEXT, rule=RULE_TEXT):
    (wt / RULE).write_text(rule)
    if notes is not None:
        (wt / NOTES).parent.mkdir(parents=True, exist_ok=True)
        (wt / NOTES).write_text(notes)


def test_rule_and_scripts_pass(repo):
    main, wt = repo
    write_rule(wt)
    (wt / f"scripts/policy_finder/{NAME}/sub").mkdir(parents=True)
    (wt / f"scripts/policy_finder/{NAME}/sub/analysis.py").write_text("")
    result = check(main)
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_no_rule_fails(repo):
    main, _ = repo
    result = check(main)
    assert result.returncode == 1
    assert f"no {RULE}" in result.stderr


def test_no_notes_fails(repo):
    main, wt = repo
    write_rule(wt, notes=None)
    result = check(main)
    assert result.returncode == 1
    assert f"no {NOTES}" in result.stderr


@pytest.mark.parametrize(
    "notes, missing",
    [
        (NOTES_TEXT.replace("## Key findings", "## Findings"), "## Key findings"),
        (NOTES_TEXT.replace("### Justification", "## Justification"), "### Just"),
        (NOTES_TEXT.replace("## Explorations", "### Explorations"), "## Explor"),
        (
            NOTES_TEXT.replace("## Hypothesis\n\nPunish early.\n\n", "")
            + "\n## Hypothesis\n",
            "### Justification",  # found, but before the moved Hypothesis
        ),
        ("", "## Explorations"),
    ],
)
def test_notes_sections_in_order(repo, notes, missing):
    main, wt = repo
    write_rule(wt, notes=notes)
    result = check(main)
    assert result.returncode == 1
    assert f"needs the section '{missing}" in result.stderr


@pytest.mark.parametrize(
    "rule, reason",
    [
        ("params: {a: x}\ncode: punishment = a\n", "must declare exactly"),
        (RULE_TEXT.replace("sweep_config:\n  a: [0, 2]\n", ""), "sweep_config"),
        (
            RULE_TEXT.replace("[0, 2]", "[-1, 2]").replace("(20 - c[..., -1])", "th.log(a)"),
            "NaN",
        ),
    ],
)
def test_invalid_rule_fails(repo, rule, reason):
    main, wt = repo
    write_rule(wt, rule=rule)
    result = check(main)
    assert result.returncode == 1
    assert reason in result.stderr
    assert f"FAIL: {RULE} does not pass validate-rule" in result.stderr


def test_rule_outside_param_limits_fails(repo):
    main, wt = repo
    write_rule(wt)
    config = {"python": sys.executable, "min_params": 2, "max_params": 2}
    (wt / ".claude/policy_finder.json").write_text(json.dumps(config))
    result = check(main)
    assert result.returncode == 1
    assert "declares 1 params, allowed 2 to 2" in result.stderr


@pytest.mark.parametrize(
    "path",
    [
        "newfile.txt",
        "configs/managers/rule_based/other.yml",
        "notes/policy_finder/other.md",
        "notes/other.md",
        f"scripts/policy_finder/{NAME}x/a.py",
        "scripts/policy_finder/check_instance.sh",
        "src.py",
    ],
)
def test_untracked_or_modified_outside_fails(repo, path):
    main, wt = repo
    write_rule(wt)
    (wt / path).parent.mkdir(parents=True, exist_ok=True)
    (wt / path).write_text("changed\n")
    result = check(main)
    assert result.returncode == 1
    assert f"outside the write paths: {path}" in result.stderr


def test_deleted_file_fails(repo):
    main, wt = repo
    write_rule(wt)
    (wt / "src.py").unlink()
    assert "outside the write paths: src.py" in check(main).stderr


def test_committed_change_outside_fails(repo):
    main, wt = repo
    write_rule(wt)
    (wt / "src.py").write_text("x = 2\n")
    git(wt, "commit", "-q", "-am", "sneak")
    result = check(main)
    assert result.returncode == 1
    assert "outside the write paths: src.py" in result.stderr


def test_commit_commits_only_write_paths(repo):
    main, wt = repo
    write_rule(wt)
    (wt / f"scripts/policy_finder/{NAME}").mkdir(parents=True)
    (wt / f"scripts/policy_finder/{NAME}/a.py").write_text("")
    result = check(main, "--commit")
    assert result.returncode == 0, result.stderr
    files = git(
        main, "diff", "--name-only", f"main...policy-finder/{NAME}"
    )
    assert files.split() == [RULE, NOTES, f"scripts/policy_finder/{NAME}/a.py"]
    assert git(wt, "status", "--porcelain") == ""
    assert check(main).returncode == 0  # still passes once committed


def test_commit_rule_only(repo):
    main, wt = repo
    write_rule(wt)
    result = check(main, "--commit")
    assert result.returncode == 0, result.stderr
    assert (
        git(wt, "log", "-1", "--format=%s")
        == f"policy-finder {NAME}: rule, notes and analysis\n"
    )


def test_committed_sweep_passes(repo):
    """pipeline.py commits the sweep configs and the merged sweep, its
    landscapes.json and its final run."""
    main, wt = repo
    write_rule(wt)
    assert check(main, "--commit").returncode == 0
    for path in (
        f"configs/simulation/policy_finder/{NAME}_sweep_p1of2.yml",
        f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json",
        f"plots/simulation/policy_finder/{NAME}_sweep/landscapes.json",
        f"configs/simulation/policy_finder/{NAME}_sweep_final.yml",
        f"plots/simulation/policy_finder/{NAME}_sweep/final/sweep.json",
    ):
        (wt / path).parent.mkdir(parents=True, exist_ok=True)
        (wt / path).write_text("{}\n")
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "sweep")
    result = check(main)
    assert result.returncode == 0, result.stderr
    (wt / f"plots/simulation/policy_finder/{NAME}_sweepx.json").write_text("")
    assert "outside the write paths" in check(main).stderr


def test_check_uses_the_instance_sobol_points(repo):
    """validate-rule draws the instance's design, not the default 256."""
    main, wt = repo
    write_rule(wt)
    config = {"python": sys.executable, "min_params": 1, "max_params": 4}
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps({**config, "sobol_points": 512})
    )
    result = check(main)
    assert result.returncode == 0, result.stderr
    assert "of 512 Sobol points" in result.stdout
    (wt / ".claude/policy_finder.json").write_text(
        json.dumps({**config, "sobol_points": 100})
    )
    assert "power of two" in check(main).stderr


def _version_2(wt, **extra):
    """Make the worktree's current version 2, starting from its HEAD (#244)."""
    config = {
        "python": sys.executable,
        "name": NAME,
        "version": 2,
        "rule_name": f"{NAME}-v2",
        "start_commit": git(wt, "rev-parse", "HEAD").strip(),
        "min_params": 1,
        "max_params": 4,
        **extra,
    }
    (wt / ".claude/policy_finder.json").write_text(json.dumps(config))


def _version_1_done(main, wt):
    """Version 1 checked, committed and swept."""
    write_rule(wt)
    (wt / f"scripts/policy_finder/{NAME}").mkdir(parents=True)
    (wt / f"scripts/policy_finder/{NAME}/a.py").write_text("x = 1\n")
    assert check(main, "--commit").returncode == 0
    sweep = wt / f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json"
    sweep.parent.mkdir(parents=True)
    sweep.write_text("{}\n")
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "sweep")


def write_v2(wt):
    (wt / f"configs/managers/rule_based/{NAME}-v2.yml").write_text(RULE_TEXT)
    (wt / f"notes/policy_finder/{NAME}-v2.md").write_text(NOTES_TEXT)


def test_version_2_checks_its_own_files(repo):
    """A later version writes its own rule and notes and the shared scripts;
    its check covers only the changes since it started."""
    main, wt = repo
    _version_1_done(main, wt)
    _version_2(wt)
    write_v2(wt)
    (wt / f"scripts/policy_finder/{NAME}/a.py").write_text("x = 2\n")  # shared
    result = check(main, "--commit")
    assert result.returncode == 0, result.stderr
    assert git(wt, "log", "-1", "--format=%s") == (
        f"policy-finder {NAME}-v2: rule, notes and analysis\n"
    )
    for path in (
        f"configs/simulation/policy_finder/{NAME}-v2_sweep.yml",
        f"plots/simulation/policy_finder/{NAME}-v2_sweep/sweep.json",
    ):
        (wt / path).parent.mkdir(parents=True, exist_ok=True)
        (wt / path).write_text("{}\n")
    assert check(main).returncode == 0  # its own sweep is allowed


def test_version_2_needs_its_own_rule(repo):
    main, wt = repo
    _version_1_done(main, wt)
    _version_2(wt)
    result = check(main)
    assert result.returncode == 1
    assert f"no configs/managers/rule_based/{NAME}-v2.yml" in result.stderr


@pytest.mark.parametrize(
    "path",
    [RULE, NOTES, f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json"],
)
@pytest.mark.parametrize("committed", [False, True])
def test_version_2_cannot_change_version_1(repo, path, committed):
    """An earlier version's rule, notes and results are read-only."""
    main, wt = repo
    _version_1_done(main, wt)
    _version_2(wt)
    write_v2(wt)
    (wt / path).write_text((wt / path).read_text() + "\n# changed\n")
    if committed:
        git(wt, "commit", "-q", "-am", "sneak")
    result = check(main)
    assert result.returncode == 1
    assert f"outside the write paths: {path}" in result.stderr


def test_no_upper_param_bound(repo):
    """max_params null: any number of params from min_params up (#244)."""
    main, wt = repo
    _version_1_done(main, wt)
    _version_2(wt, max_params=None)
    write_v2(wt)
    many = "\n".join(
        f"  p{i}: {{definition: weight {i}, type: float}}" for i in range(6)
    )
    rule = (
        f"params:\n{many}\nsweep_config:\n"
        + "\n".join(f"  p{i}: [0, 1]" for i in range(6))
        + "\ncode: |\n  punishment = (p0 + p1 + p2 + p3 + p4 + p5) * (20 - c[..., -1])\n"
    )
    (wt / f"configs/managers/rule_based/{NAME}-v2.yml").write_text(rule)
    result = check(main)
    assert result.returncode == 0, result.stderr


# -- the notes' template: the open-weight path and single-idea mode ----------

OPEN_NOTES = """# {stem}

## Explorations

1. Contributions by round.

## Findings

1. They rise.
{change}
## Rule

Punish early.

## Rationale

Finding 1.
"""
CHANGE = """
## Change

- Base version: probe1
- Operation: replace
- What changed: a cap instead of a slope
"""


def _open_weight(main, wt, notes, **conf):
    """An open-weight instance's version 2 (single-idea) or 1 (zero-shot)."""
    if conf.get("mode") == "single_idea":
        _version_1_done(main, wt)
        _version_2(wt, harness="opencode", base_version=NAME, **conf)
        stem = f"{NAME}-v2"
    else:
        config = json.loads((wt / ".claude/policy_finder.json").read_text())
        (wt / ".claude/policy_finder.json").write_text(
            json.dumps({**config, "harness": "opencode", **conf}))
        stem = NAME
    (wt / f"configs/managers/rule_based/{stem}.yml").write_text(RULE_TEXT)
    (wt / f"notes/policy_finder/{stem}.md").parent.mkdir(parents=True, exist_ok=True)
    (wt / f"notes/policy_finder/{stem}.md").write_text(notes.format(stem=stem))


@pytest.mark.parametrize("mode, change", [("free", ""), ("single_idea", CHANGE)])
def test_open_weight_notes_pass(repo, mode, change):
    main, wt = repo
    _open_weight(main, wt, OPEN_NOTES.replace("{change}", change), mode=mode)
    result = check(main)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mode, notes, reason", [
    ("free", NOTES_TEXT, "no section '## Findings'"),
    ("single_idea", OPEN_NOTES.replace("{change}", ""), "no section '## Change'"),
    ("single_idea", OPEN_NOTES.replace("{change}", "\n## Change\n"),
     "the section '## Change' is empty"),
    ("free", OPEN_NOTES.replace("{change}", "").replace("Finding 1.\n", ""),
     "the section '## Rationale' is empty"),
])
def test_open_weight_notes_rejected(repo, mode, notes, reason):
    main, wt = repo
    _open_weight(main, wt, notes, mode=mode)
    result = check(main)
    assert result.returncode == 1
    assert reason in result.stderr


@pytest.mark.parametrize("change, ok", [("\n## Change\n\nAnything.\n", True), ("", False)])
def test_claude_single_idea_needs_the_change_heading(repo, change, ok):
    """The handover-style headings; only the heading of Change is checked."""
    main, wt = repo
    _version_1_done(main, wt)
    _version_2(wt, mode="single_idea", base_version=NAME)
    write_v2(wt)
    (wt / f"notes/policy_finder/{NAME}-v2.md").write_text(NOTES_TEXT + change)
    assert (check(main).returncode == 0) == ok


def test_free_instance_needs_no_change_section(repo):
    main, wt = repo
    _version_1_done(main, wt)
    _version_2(wt)
    write_v2(wt)
    assert check(main).returncode == 0


def test_base_version_is_the_best_final(tmp_path):
    """instance_settings: the earlier version with the highest final pool."""
    sys.path.insert(0, str(CHECK.parent))
    import instance_settings

    def final(stem, pool):
        path = tmp_path / f"plots/simulation/policy_finder/{stem}_sweep/final"
        path.mkdir(parents=True)
        points = [{"name": "gp", "pool": pool}, {"name": "other", "pool": 99.0}]
        (path / "sweep.json").write_text(
            json.dumps({"best_name": "gp", "points": points})
        )

    assert instance_settings.base_version(str(tmp_path), "x", 2) == "x"
    final("x", 60.0)
    final("x-v2", 64.0)
    final("x-v4", 64.0)  # x-v3 has no final; a tie goes to the earlier
    assert instance_settings.base_version(str(tmp_path), "x", 5) == "x-v2"
    assert instance_settings.base_version(str(tmp_path), "x", 2) == "x"
