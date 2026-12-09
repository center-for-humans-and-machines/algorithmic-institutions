"""Tests for scripts/policy_finder/agent_runner.py: the command, the slots,
the transcripts and the key scrub."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "policy_finder/agent_runner.py"
SPEC = importlib.util.spec_from_file_location("agent_runner", SCRIPT)
ar = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ar)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The run apt-1's home under PF_AGENT_ROOT."""
    monkeypatch.setenv("PF_AGENT_ROOT", str(tmp_path / "runs"))
    path = tmp_path / "runs/apt-1/home"
    path.mkdir(parents=True)
    return path


def test_parse_result_takes_the_last_json_line():
    assert ar.parse_result('x\n{"a": 1}\n{"result": "r"}\n') == {"result": "r"}
    assert ar.parse_result("no json") is None


def test_slots_are_exclusive(tmp_path):
    with ar.slot(tmp_path, slots=2) as a:
        with ar.slot(tmp_path, slots=2) as b:
            assert {a, b} == {0, 1}


def test_command_runs_the_runner_on_the_prompt():
    command = ar.command("Design your rule.", "pf-x", ["notes/policy_finder"])
    # the runner's own source, run by the container's python, on the prompt
    assert command[:2] == ["python3", "-c"] and "def summarize" in command[2]
    assert command[command.index("--key-env") + 1] == "PF_LLM_API_KEY"
    assert command[command.index("--write-dir") + 1] == "notes/policy_finder"
    assert not any("openrouter" in part or "usage" in part for part in command[3:])
    # OpenCode's own timeout, below the container's (opencode_run.py redacts after it)
    options = ar.runner_options()
    assert float(options[options.index("--timeout") + 1]) < ar.TIMEOUT


def test_a_run_id_is_an_apptainer_run(home):
    with pytest.raises(ar.AgentError, match="not an apptainer agent run"):
        ar.run_dir("../x")


def test_transcripts_are_the_runners_files(home):
    out = home / "opencode"
    out.mkdir()
    (out / "session.json").write_text("{}")
    assert ar.transcripts("apt-1") == (str(out), [str(out / "session.json")])


def test_scrub_finds_the_key_by_its_hash(home, tmp_path):
    spec = importlib.util.spec_from_file_location("opencode_run", ar.OPENCODE_RUN)
    oc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oc)
    key = "sk-or-v1-" + "cd34" * 16
    (home / "opencode").mkdir()
    (home / ar.KEY_HASH).write_text(json.dumps(oc.key_hash(key)))
    (home / "opencode/events.jsonl").write_text(f'{{"text": "key={key}"}}\n')
    copy = tmp_path / "copy.jsonl"
    copy.write_text(f"Bearer {key} and more\n")
    data = home / ".local/share/opencode"
    (data / "log").mkdir(parents=True)
    (data / "opencode.db").write_text(key)
    texts, hits = ar.scrub("apt-1", [copy], texts=[f"report {key}"])
    assert texts == ["report [redacted]"] and len(hits) == 2
    assert key not in copy.read_text() and "[redacted]" in copy.read_text()
    assert key not in (home / "opencode/events.jsonl").read_text()
    assert not (data / "opencode.db").exists()


def test_scrub_without_a_hash_says_so(home):
    lines = []
    ar.scrub("apt-1", [], log=lines.append)
    assert "not scanned" in lines[0]


def test_a_tool_budget_other_than_the_prompts_is_passed_as_an_override(monkeypatch):
    monkeypatch.delenv("PF_TOOL_BUDGET", raising=False)
    monkeypatch.delenv("PF_TOOL_WARN", raising=False)
    options = ar.runner_options()
    assert options[-4:] == ["--tool-budget", "100", "--tool-warn", "10"]
    assert "--budget-override" not in options
    for env in ({"PF_TOOL_BUDGET": "12"}, {"PF_TOOL_WARN": "3"}, {"PF_TOOL_BUDGET": "0"}):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        assert ar.runner_options()[-1] == "--budget-override"
        for key in env:
            monkeypatch.delenv(key)
