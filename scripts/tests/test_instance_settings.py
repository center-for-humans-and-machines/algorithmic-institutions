"""Tests for a policy-finder instance's settings per version (#236, #244)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "policy_finder/instance_settings.py"
SPEC = importlib.util.spec_from_file_location("instance_settings", SCRIPT)
inst = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inst)

NAME = "probe1"


def test_rule_name():
    assert inst.rule_name(NAME, 1) == NAME
    assert inst.rule_name(NAME, 3) == f"{NAME}-v3"


def test_write_paths():
    assert inst.write_paths(NAME, 2) == (
        f"configs/managers/rule_based/{NAME}-v2.yml",
        f"notes/policy_finder/{NAME}-v2.md",
        f"scripts/policy_finder/{NAME}",
    )


@pytest.fixture
def wt(tmp_path):
    wt = (tmp_path / NAME).resolve()
    wt.mkdir()
    return wt


MODEL = ("--model", "zai-org/GLM-5.3", "--base-url", "http://node:8000/v1")


def write(wt, monkeypatch, *flags):
    argv = ["settings", str(wt), NAME, "--start-commit", "abc", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    inst.main()
    return json.loads((wt / ".claude/policy_finder.json").read_text())


def test_version_1(wt, monkeypatch):
    instance = write(wt, monkeypatch, *MODEL, "--python", "/py")
    assert instance == {
        "name": NAME,
        "version": 1,
        "rule_name": NAME,
        "start_commit": "abc",
        "min_params": 0,
        "max_params": 5,
        "sobol_points": 256,
        "python": "/py",
        "model": "zai-org/GLM-5.3",
        "base_url": "http://node:8000/v1",
        "setting": "exp2",
    }
    # the write paths' folders exist, for the container's read-write mounts
    for path in ("configs/managers/rule_based", "notes/policy_finder",
                 f"scripts/policy_finder/{NAME}"):
        assert (wt / path).is_dir(), path
    # no Claude Code settings: only the driver's instance file
    assert sorted(p.name for p in (wt / ".claude").iterdir()) == ["policy_finder.json"]


def test_later_versions_keep_the_model(wt, monkeypatch):
    first = write(wt, monkeypatch, *MODEL, "--mode", "single_idea")
    assert first["mode"] == "single_idea" and "base_version" not in first
    second = write(wt, monkeypatch, "--version", "2", "--mode", "single_idea")
    assert second["rule_name"] == f"{NAME}-v2" and second["base_version"] == NAME
    assert (second["model"], second["base_url"]) == ("zai-org/GLM-5.3", "http://node:8000/v1")


@pytest.mark.parametrize("flags", [("--model", "m"), ("--base-url", "http://x")])
def test_a_first_version_needs_model_and_base_url(wt, monkeypatch, flags):
    with pytest.raises(SystemExit, match="needs --model"):
        write(wt, monkeypatch, *flags)


@pytest.mark.parametrize("flags, why", [
    (("--max-params", "4"), "0 to 5"),
    (("--version", "2"), "first version only"),
])
def test_what_the_prompts_cannot_say_is_refused(wt, monkeypatch, flags, why):
    with pytest.raises(SystemExit, match=why):
        write(wt, monkeypatch, *MODEL, *flags)
    with pytest.raises(SystemExit):
        write(wt, monkeypatch, *MODEL, "--setting", "exp2_diff")


def test_check_writes_nothing(wt, monkeypatch):
    """new_instance.sh runs --check before it makes a branch or worktree."""
    missing = wt / "not-yet"
    argv = ["settings", str(missing), NAME, "--start-commit", "none", "--check", *MODEL]
    monkeypatch.setattr(sys, "argv", argv)
    inst.main()
    assert not missing.exists()
    monkeypatch.setattr(sys, "argv", argv[:-4])
    with pytest.raises(SystemExit, match="needs --model"):
        inst.main()
