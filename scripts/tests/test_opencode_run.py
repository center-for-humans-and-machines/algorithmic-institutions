"""Tests for scripts/policy_finder/opencode_run.py: the summary and the redaction."""

import gzip
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "policy_finder/opencode_run.py"
SPEC = importlib.util.spec_from_file_location("opencode_run", SCRIPT)
oc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(oc)


def _assistant(text, input_tokens, cached, tools=0):
    parts = [{"type": "tool"}] * tools + [{"type": "step-finish"}]
    if text:
        parts.append({"type": "text", "text": text})
    return {"info": {"role": "assistant", "modelID": "q/c", "providerID": "openrouter",
                     "cost": 0.5, "tokens": {"input": input_tokens, "output": 3,
                                             "reasoning": 1,
                                             "cache": {"read": cached, "write": 0}}},
            "parts": parts}


def test_summarize_sums_the_assistant_messages():
    session = {"messages": [
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Design."}]},
        _assistant("thinking aloud", 100, 0, tools=2),
        _assistant("", 120, 90, tools=1),
        _assistant("the report", 130, 110),
    ]}
    s = oc.summarize(session)
    assert s["result"] == "the report"
    assert s["tokens"] == {"input": 350, "output": 9, "reasoning": 3, "cache_read": 200,
                           "cache_write": 0}
    assert s["cost_catalog_usd"] == 1.5 and s["models"] == ["openrouter/q/c"]
    assert (s["steps"], s["tool_calls"]) == (3, 3)


def test_redact_tree(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a/notes.md").write_text("key sk-or-v1-secret here\n")
    (tmp_path / "clean.txt").write_text("nothing\n")
    hits = oc.redact_tree(tmp_path, "sk-or-v1-secret")
    assert hits == [str(tmp_path / "a/notes.md")]
    assert (tmp_path / "a/notes.md").read_text() == "key [redacted] here\n"
    assert oc.redact_tree(tmp_path, "") == []


GOOD = {"result": "the report", "models": ["openrouter/q/c"], "agent": "policy-finder",
        "final_error": None}


def test_the_report_is_the_final_turns_last_text():
    user = {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Design."}]}
    # the report, then a todowrite call, then an empty final message: a success
    session = {"messages": [user, _assistant("thinking aloud", 10, 0, tools=2),
                            _assistant("the report", 10, 0, tools=1),
                            _assistant("", 10, 0)]}
    s = oc.summarize(session)
    assert s["result"] == "the report"
    assert oc.failures({**s, "agent": "policy-finder"}, 0, "", "openrouter/q/c", None) == []
    # text of an earlier turn is not this turn's report
    session = {"messages": [_assistant("old report", 10, 0), user, _assistant("", 10, 0)]}
    assert oc.summarize(session)["result"] == ""


def test_interim_text_then_an_error_fails():
    failed = _assistant("", 10, 0)
    failed["info"]["error"] = {"name": "APIError", "data": {"message": "429"}}
    session = {"messages": [_assistant("Let me look at the data.", 10, 0, tools=1), failed]}
    s = {**oc.summarize(session), "agent": "policy-finder"}
    assert s["result"] == "Let me look at the data."
    why = oc.failures(s, 0, "", "openrouter/q/c", None)
    assert len(why) == 1 and "ended in an error" in why[0]


@pytest.mark.parametrize("change, code, stderr, event, reason", [
    ({}, 1, "", None, "exited with 1"),
    ({}, 0, 'agent "policy-finder" not found. Falling back to default agent', None,
     "did not load"),
    ({"agent": "build"}, 0, "", None, "ran agent build"),
    ({"final_error": {"name": "APIError"}}, 0, "", None, "ended in an error"),
    ({}, 0, "", '{"name": "APIError"}', "reported an error"),
    ({"models": ["openrouter/other/m"]}, 0, "", None, "not openrouter/q/c"),
])
def test_failures(change, code, stderr, event, reason):
    assert oc.failures(GOOD, 0, "", "openrouter/q/c", None) == []
    why = oc.failures({**GOOD, **change}, code, stderr, "openrouter/q/c", event)
    assert len(why) == 1 and reason in why[0]


@pytest.mark.parametrize("ended", oc.LIMITS)
def test_a_limit_is_no_failure(ended):
    """At a limit, OpenCode's exit, the final error and a missing report are
    what the stop causes: the pipeline judges the notes and the rule."""
    stopped = {**GOOD, "result": "", "final_error": {"name": "MessageAbortedError"}}
    assert oc.failures(stopped, 1, "", "openrouter/q/c", '{"name": "x"}', ended=ended) == []
    # the harness's own failures stay
    assert oc.failures({**stopped, "models": ["openrouter/o/m"]}, 1, "", "openrouter/q/c",
                       None, ended=ended)


@pytest.mark.parametrize("summary, timed_out, overflow, loop, ended", [
    (GOOD, False, None, None, "finished"),
    ({**GOOD, "final_error": {"name": "APIError"}}, False, None, None, "error"),
    ({**GOOD, "tool_budget": {"ended_verified": True}}, True, None, {"x": 1},
     "tool_budget"),
    # a forged state file: `ended` without the calls in the event stream
    ({**GOOD, "tool_budget": {"ended": True}}, False, None, None, "finished"),
    # an endpoint error at the end, after an unrecovered overflow
    ({**GOOD, "final_error": {"name": "APIError"}}, False, {"recovered": False}, None,
     "error"),
    (GOOD, True, None, {"x": 1}, "loop_guard"),
    (GOOD, True, {"recovered": False}, None, "time_limit"),
    ({**GOOD, "final_error": {"name": "ContextOverflowError"}}, False,
     {"recovered": False}, None, "context_overflow"),
    (GOOD, False, {"recovered": True}, None, "finished"),
    ({**GOOD, "final_finish": "length"}, False, None, None, "output_limit"),
])
def test_ended_by(summary, timed_out, overflow, loop, ended):
    assert oc.ended_by(summary, timed_out, overflow, loop) == ended


def test_a_local_model_is_compared_by_its_served_name():
    good = {**GOOD, "models": ["local/Qwen/Qwen3-Coder-Next"]}
    assert oc.failures(good, 0, "", "local/Qwen/Qwen3-Coder-Next", None) == []


def test_last_event_error(tmp_path):
    events = tmp_path / "e.jsonl"
    events.write_text('{"type": "error", "error": {"name": "Retry"}}\n'
                      '{"type": "step_finish"}\n')
    assert oc.last_event_error(events) is None
    with open(events, "a") as f:
        f.write('{"type": "error", "error": {"name": "APIError"}}\n')
    assert "APIError" in oc.last_event_error(events)


# -- main(), with a fake `opencode` on PATH and a dummy key ---------------------

KEY = "sk-or-v1-" + "ab12" * 16
FAKE = r'''#!/usr/bin/env python3
import json, os, sys, time
mode = os.environ["FAKE_MODE"]
key = os.environ.get("OPENROUTER_API_KEY", "")
state = os.environ.get("PF_TOOL_BUDGET_STATE")
if sys.argv[1] == "run" and state and mode not in ("noplugin", "budget"):
    # the plugin writes its state when it loads
    json.dump({"budget": int(os.environ["PF_TOOL_BUDGET"]), "calls": 0, "ended": False},
              open(state, "w"))
if sys.argv[1] == "run" and mode == "noplugin":
    mode = "ok"
if sys.argv[1] == "run" and mode == "replay":  # a real run's events, exit 1
    for line in open(os.environ["FAKE_EVENTS"]):
        print(json.dumps({**json.loads(line), "sessionID": "ses_1"}), flush=True)
    if os.environ.get("FAKE_HANG"):  # a looping agent goes on until stopped
        time.sleep(60)
    sys.exit(1)
if sys.argv[1] == "export" and mode == "replay":
    print(open(os.environ["FAKE_SESSION"]).read())
    sys.exit(0)
if sys.argv[1] == "run" and mode == "budget":  # the plugin ended it at the budget
    # OpenCode's own joining (cli/cmd/run.ts): quoted where an argument has a space
    words = sys.argv[sys.argv.index("--") + 1:]
    open(os.environ["FAKE_PROMPT"], "w").write(
        " ".join(f'"{w}"' if " " in w else w for w in words))
    for i in range(3):
        print(json.dumps({"type": "tool_use", "sessionID": "ses_1",
                          "part": {"tool": "bash", "state": {"status": "completed"}}}))
    json.dump({"budget": 3, "warn_left": 1, "calls": 3, "refused": 1, "ended": True,
               "end_reason": "tool budget"}, open(os.environ["PF_TOOL_BUDGET_STATE"], "w"))
    sys.exit(1)  # OpenCode exits 1 after the abort
if sys.argv[1] == "export" and mode == "budget":
    print(json.dumps({"info": {"agent": "policy-finder"}, "messages": [
        {"info": {"role": "assistant", "providerID": "openrouter", "modelID": "q/c",
                  "error": {"name": "MessageAbortedError", "data": {"message": "Aborted"}},
                  "tokens": {"input": 5, "output": 1}}, "parts": []}]}))
    sys.exit(0)
if sys.argv[1] == "run":
    print(json.dumps({"type": "step_start", "sessionID": "ses_1", "text": key}), flush=True)
    if mode == "hang":
        time.sleep(60)
    sys.exit(1 if mode == "exit1" else 0)
if sys.argv[1] == "export":
    if mode == "badexport":
        print("[]")
    elif mode != "noexport":
        print(json.dumps({"info": {"agent": "policy-finder"}, "messages": [
            {"info": {"role": "assistant", "providerID": "openrouter", "modelID": "q/c",
                      "tokens": {"input": 5, "output": 1}},
             "parts": [{"type": "text", "text": "report, key " + key}]}]}))
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "opencode").write_text(FAKE.replace("/usr/bin/env python3", sys.executable))
    (bin_dir / "opencode").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    repo = tmp_path / "repo"
    (repo / ".opencode").mkdir(parents=True)
    (repo / ".opencode/opencode.json").write_text('{"model": "openrouter/q/c"}')
    (repo / "notes").mkdir()
    (repo / "notes/n.md").write_text(f"my env said {KEY}\n")
    data = tmp_path / "home/.local/share/opencode"
    (data / "log").mkdir(parents=True)
    (data / "log/x.log").write_text(f"log {KEY}\n")
    (data / "opencode.db").write_text(KEY)
    monkeypatch.setattr(oc, "DATA", str(data))
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    out = tmp_path / "home/opencode"

    def run(mode, *extra):
        monkeypatch.setenv("FAKE_MODE", mode)
        return oc.main(["Design.", "--title", "t", "--out", str(out), "--repo", str(repo),
                        "--write-dir", "notes", *extra])
    return run, out, repo, data


def _summary(capsys):
    printed = capsys.readouterr().out
    assert KEY not in printed
    return json.loads(printed.strip().splitlines()[-1])


def _clean(out, repo, data):
    for path in [*out.rglob("*"), *repo.rglob("*.md")]:
        if path.is_file():
            assert KEY not in path.read_text(errors="replace"), path
    assert not list(data.rglob("*.db")) and not list((data / "log").iterdir())


def test_main_success_redacts_everything(fake, capsys):
    run, out, repo, data = fake
    assert run("ok") == 0
    s = _summary(capsys)
    assert s["failures"] == [] and s["result"] == "report, key [redacted]"
    _clean(out, repo, data)
    # the salted hash beside the out folder, for the pipeline's scrub
    info = json.loads((out.parent / oc.KEY_HASH).read_text())
    assert oc.key_hash(KEY, info["salt"])["sha256"] == info["sha256"]


@pytest.mark.parametrize("mode, reason", [
    ("exit1", "exited with 1"),
    ("noexport", "not openrouter/q/c"),
    ("badexport", "not openrouter/q/c"),
])
def test_main_failures_exit_non_zero(fake, capsys, mode, reason):
    run, out, repo, data = fake
    assert run(mode) != 0
    s = _summary(capsys)
    assert s["is_error"] and any(reason in f for f in s["failures"])
    _clean(out, repo, data)


def test_main_timeout_kills_and_still_redacts(fake, capsys):
    """The time limit ends the session, and is no failure (ended_by)."""
    run, out, repo, data = fake
    assert run("hang", "--timeout", "1") == 0
    s = _summary(capsys)
    assert s["timed_out"] and s["ended_by"] == "time_limit" and s["failures"] == []
    assert s["opencode_exit_code"] == 124
    _clean(out, repo, data)


def test_main_cap_with_unknown_usage_does_not_start(fake, capsys):
    run, out, repo, data = fake
    assert run("ok", "--usage-url", "http://127.0.0.1:9/key", "--max-usage", "5") == 3
    s = _summary(capsys)
    assert s["budget_exhausted"] and "unknown" in s["error"]
    assert not (out / "events.jsonl").exists()



class _Answer:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps({"data": self.data}).encode()


def _endpoint(monkeypatch, *answers):
    """OpenRouter's key endpoint: each call takes the next answer (an
    exception is raised)."""
    queue = list(answers)
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return _Answer(answer)
    monkeypatch.setattr(oc.urllib.request, "urlopen", urlopen)
    return calls


URL = ["--usage-url", "https://openrouter.ai/api/v1/key"]


def test_a_key_at_its_credit_limit_does_not_start(fake, capsys, monkeypatch):
    run, out, repo, data = fake
    _endpoint(monkeypatch, {"usage": 5.0, "limit": 5, "limit_remaining": 0})
    assert run("ok", *URL) == 3
    s = _summary(capsys)
    assert s["budget_exhausted"] and "credit limit" in s["error"]


def test_require_key_limit_refuses_a_non_numeric_limit(fake, capsys, monkeypatch):
    run, out, repo, data = fake
    _endpoint(monkeypatch, {"usage": 1.0, "limit": "abc", "limit_remaining": None})
    assert run("ok", *URL, "--require-key-limit") == 3
    assert "numeric credit limit" in _summary(capsys)["error"]


def test_a_network_blip_is_retried_and_an_unknown_limit_warns(fake, capsys, monkeypatch):
    run, out, repo, data = fake
    calls = _endpoint(monkeypatch, OSError("blip"),
                      {"usage": 1.0, "limit": None, "limit_remaining": None})
    assert run("ok", *URL, "--max-usage", "5") == 0
    assert len(calls) >= 2
    s = _summary(capsys)
    assert "no credit limit" in s["warnings"][0]
    _endpoint(monkeypatch, OSError("down"))
    assert oc.key_info(URL[1], wait=0) is None


def test_a_read_only_file_is_made_writable_and_redacted(fake, capsys):
    run, out, repo, data = fake
    locked = repo / "notes/locked.md"
    locked.write_text(f"key {KEY}\n")
    locked.chmod(0o444)
    assert run("ok") == 0
    s = _summary(capsys)
    assert "redaction_errors" not in s and KEY not in locked.read_text()
    assert not list(data.rglob("*.db"))


def test_a_file_that_keeps_the_key_fails_the_run(fake, capsys, monkeypatch):
    run, out, repo, data = fake
    locked = repo / "notes/locked.md"
    locked.write_text(f"key {KEY}\n")
    locked.chmod(0o444)

    def no_chmod(path, mode):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(oc.os, "chmod", no_chmod)
    try:
        assert run("ok") != 0
    finally:
        locked.chmod(0o644)
    s = _summary(capsys)
    assert s["is_error"] and any("could not be redacted" in f for f in s["failures"])
    assert KEY not in (repo / "notes/n.md").read_text()  # the walk went on
    assert not list(data.rglob("*.db"))


def test_a_local_server_key_is_redacted_and_openrouter_never_called(
        fake, capsys, monkeypatch):
    run, out, repo, data = fake
    monkeypatch.setattr(oc.urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("called the network"))
    monkeypatch.setenv("PF_LLM_API_KEY", KEY)
    monkeypatch.delenv("OPENROUTER_API_KEY")
    (repo / ".opencode/opencode.json").write_text('{"model": "openrouter/q/c"}')
    assert run("ok", "--key-env", "PF_LLM_API_KEY", "--max-usage", "5") == 0
    _summary(capsys)
    for path in [*out.rglob("*"), *repo.rglob("*.md")]:
        if path.is_file():
            assert KEY not in path.read_text(errors="replace")



# -- the stray kill: an explicit opt-in, plus the guard --------------------------

@pytest.fixture
def proc(tmp_path):
    root = tmp_path / "proc"
    for pid in ("1", "7", "8"):
        (root / pid).mkdir(parents=True)
    (root / "1/cmdline").write_bytes(b"/sbin/docker-init\0--\0python3\0")
    (root / "self").mkdir()
    return root


def test_own_pid_namespace(proc):
    assert oc.own_pid_namespace(str(proc), ppid=1)
    assert not oc.own_pid_namespace(str(proc), ppid=5)
    (proc / "1/cmdline").write_bytes(b"appinit\0")  # Apptainer's init
    assert not oc.own_pid_namespace(str(proc), ppid=1)


def test_kill_strays_needs_the_flag(proc):
    def kill(pid, sig):
        pytest.fail("killed without --kill-strays")
    assert oc.kill_strays(False, str(proc), kill=kill, ppid=1) == {
        "enabled": False, "guard_matched": False, "killed": 0}


def test_kill_strays_with_the_flag_and_the_guard(proc):
    killed = []

    def kill(pid, sig):
        killed.append(pid)
        import shutil
        shutil.rmtree(proc / str(pid))
    out = oc.kill_strays(True, str(proc), kill=kill, ppid=1, wait=0.5)
    assert out == {"enabled": True, "guard_matched": True, "killed": 2}
    assert sorted(killed) == [7, 8]
    (proc / "1/cmdline").write_bytes(b"appinit\0")
    assert oc.kill_strays(True, str(proc), kill=kill, ppid=1)["guard_matched"] is False


# -- compaction (OpenCode 1.19.6, a real export: tests/fixtures) ---------------

COMPACTED = Path(__file__).resolve().parent / "fixtures/opencode_compacted_session.json"


def test_a_compacted_session_reports_its_final_text():
    s = oc.summarize(json.loads(COMPACTED.read_text()))
    assert (s["result"], s["compactions"], s["ended_on"]) == ("FINAL REPORT", 1, "text")


def test_the_compaction_summary_is_never_the_report():
    session = json.loads(COMPACTED.read_text())
    session["messages"] = session["messages"][:-2]  # ends on the summary
    s = oc.summarize(session)
    assert s["result"] == "" and s["ended_on"] == "tool_call"


def test_a_report_before_a_compaction_is_kept():
    session = json.loads(COMPACTED.read_text())
    first = session["messages"][1]
    first["parts"].insert(1, {"type": "text", "text": "EARLY REPORT"})
    session["messages"] = session["messages"][:-1]  # nothing after the continue
    assert oc.summarize(session)["result"] == "EARLY REPORT"


def test_a_replayed_prompt_does_not_start_a_turn():
    session = json.loads(COMPACTED.read_text())
    replay = json.loads(json.dumps(session["messages"][0]))  # the prompt, copied
    session["messages"].insert(4, replay)
    session["messages"][-1]["parts"] = [p for p in session["messages"][-1]["parts"]
                                       if p["type"] != "text"]
    session["messages"][1]["parts"].insert(1, {"type": "text", "text": "EARLY REPORT"})
    assert oc.summarize(session)["result"] == "EARLY REPORT"


def test_ended_on_marks_an_interim_text():
    session = {"messages": [_assistant("Let me look at the data.", 10, 0, tools=1),
                            _assistant("", 10, 0)]}
    s = oc.summarize(session)
    assert s["ended_on"] == "empty_after_tool_call" and s["report_chars"] == 24


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def overflow_run(name, tmp_path, drop_compactions=False):
    """A real run's events and session (trimmed), and the runner's verdict
    inputs from them."""
    data = json.loads((FIXTURES / f"opencode_overflow_recovered_{name}.json").read_text())
    events, session = data["events"], data["session"]
    if drop_compactions:
        session["messages"] = [m for m in session["messages"]
                               if not oc._compaction_summary(m["info"])]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return oc.overflow_attempt(oc.error_events(path), session)


@pytest.mark.parametrize("name", ["check", "qwen"])
def test_an_overflow_is_recorded_with_whether_opencode_recovered(name, tmp_path):
    # 993218's compaction check and pfq-exp1-20261127-9-v6's first run: the
    # server refused a request, OpenCode compacted and went on
    assert overflow_run(name, tmp_path) == {"overflows": 1, "recovered": True}
    assert overflow_run(name, tmp_path, drop_compactions=True) == {
        "overflows": 1, "recovered": False}


@pytest.mark.parametrize("name", ["check", "qwen"])
def test_a_recovered_overflow_is_recorded_not_a_failure(name, fake, capsys, monkeypatch):
    # the whole runner (main), a fake OpenCode replaying the real run
    run, out, repo, data = fake
    fixture = json.loads((FIXTURES / f"opencode_overflow_recovered_{name}.json").read_text())
    events = out.parent / "replay_events.jsonl"
    events.write_text("".join(json.dumps(e) + "\n" for e in fixture["events"]))
    session = out.parent / "replay_session.json"
    model = fixture["session"]["messages"][1]["info"]
    (repo / ".opencode/opencode.json").write_text(json.dumps(
        {"model": f"{model['providerID']}/{model['modelID']}"}))
    session.write_text(json.dumps(fixture["session"]))
    monkeypatch.setenv("FAKE_EVENTS", str(events))
    monkeypatch.setenv("FAKE_SESSION", str(session))
    run("replay")
    summary = _summary(capsys)
    assert summary["overflow"] == {"overflows": 1, "recovered": True}
    assert summary["ended_by"] != "context_overflow"
    assert not any("context" in f for f in summary["failures"])


def test_a_step_at_the_output_limit_ends_the_session_and_is_no_failure():
    session = {"info": {"agent": "policy-finder"}, "messages": [
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Design."}]},
        {"info": {"role": "assistant", "providerID": "local", "modelID": "m",
                  "finish": "length", "tokens": {"input": 5, "output": 32000}},
         "parts": [{"type": "text", "text": "Let me think about the rule ..."}]}]}
    summary = oc.summarize(session)
    assert summary["length_stops"] == 1 and summary["final_finish"] == "length"
    assert oc.ended_by(summary) == "output_limit"
    assert oc.failures(summary, 0, "", "local/m", None, ended="output_limit") == []


def test_the_output_cap_is_the_models_output_limit(fake, capsys):
    run, out, repo, data = fake
    (repo / ".opencode/opencode.json").write_text(json.dumps({
        "model": "openrouter/q/c",
        "provider": {"openrouter": {"models": {"q/c": {"limit": {"output": 262144}}}}}}))
    run("ok")
    assert _summary(capsys)["output_limit"] == 262144
    assert oc.configured_output_limit(repo) == 262144


# -- loops of failing tool calls (LoopWatch) -------------------------------------

def loop_events(run):
    """A real run's events (tool inputs and outputs dropped, but for the error
    of a call of tool `invalid`): apt-164 (370 `write` calls without
    `filePath`, status `error`, stopped by hand), apt-42 (431 denied calls),
    apt-225 (684 calls of an unavailable tool `run`, recorded as tool
    `invalid`, status `completed`) and apt-141 (5 failing `write` calls, then
    the agent fixed them)."""
    with gzip.open(FIXTURES / f"opencode_events_{run}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def first_trip(events, limit=oc.LOOP_LIMIT):
    watch = oc.LoopWatch(limit)
    for i, event in enumerate(events):
        if watch.feed(event):
            return i, watch.tripped
    return None, None


@pytest.mark.parametrize("run, tool, error", [
    ("apt164", "write", "SchemaError(Missing key"),
    ("apt42", "bash", "prevents you from using this specific tool call"),
    ("apt225", "invalid", "Model tried to call unavailable tool 'run'"),
])
def test_a_loop_of_failing_calls_trips_at_the_limit(run, tool, error):
    events = loop_events(run)
    i, tripped = first_trip(events)
    assert tripped["tool"] == tool and error in tripped["error"]
    assert tripped["repeats"] == oc.LOOP_LIMIT and tripped["steps"] == oc.LOOP_LIMIT
    calls = [e for e in events[: i + 1] if e["type"] == "tool_use"]
    assert len(calls) < len([e for e in events if e["type"] == "tool_use"]) - 300


def test_retries_that_recover_and_repeated_successes_do_not_trip():
    assert first_trip(loop_events("apt141")) == (None, None)  # 5 failures, then fixed
    assert first_trip(loop_events("apt164"), limit=371) == (None, None)
    ok = {"type": "tool_use", "part": {"tool": "read", "state": {"status": "completed"}}}
    bad = {"type": "tool_use", "part": {"tool": "write",
                                        "state": {"status": "error", "error": "e"}}}
    other = {"type": "tool_use", "part": {"tool": "write",
                                          "state": {"status": "error", "error": "f"}}}
    text, step = {"type": "text"}, {"type": "step_start"}
    assert first_trip([ok] * 100) == (None, None)
    assert first_trip(([step, bad, text] * 19 + [ok]) * 5) == (None, None)
    assert first_trip(([step, bad] * 19 + [other]) * 5) == (None, None)
    assert first_trip([step, bad, text] * 20)[1]["repeats"] == 20  # text: no reset
    assert first_trip([step, bad] * 100, limit=0) == (None, None)
    # one step's 25 parallel calls failing alike, then a success: no loop
    assert first_trip([step] + [bad] * 25 + [step, ok]) == (None, None)
    assert first_trip([step] + [bad] * 25 + [step, bad, step, bad])[1]["steps"] == 3


def test_a_looping_run_is_stopped_and_ended_by_the_loop_guard(fake, capsys, monkeypatch):
    run, out, repo, data = fake
    events = out.parent / "replay_events.jsonl"
    events.parent.mkdir(parents=True, exist_ok=True)
    events.write_text("".join(json.dumps(e) + "\n" for e in loop_events("apt164")))
    monkeypatch.setenv("FAKE_EVENTS", str(events))
    monkeypatch.setenv("FAKE_HANG", "1")
    started = time.monotonic()
    run("replay", "--timeout", "50")
    s = _summary(capsys)
    assert time.monotonic() - started < 30  # stopped, not at the time limit
    assert s["opencode_exit_code"] == 128 + signal.SIGTERM and not s.get("timed_out")
    assert s["tool_loop"]["tool"] == "write" and s["tool_loop"]["repeats"] == 20
    assert s["tool_loop"]["steps"] == 20
    # a limit: judged by what it wrote; the stop itself is no failure (the
    # fake exports no session, which is one)
    assert s["ended_by"] == "loop_guard"
    assert not any("loop" in f or "exited" in f for f in s["failures"])
    _clean(out, repo, data)


def test_a_malformed_event_is_skipped_and_the_watch_goes_on(tmp_path):
    bad = {"type": "tool_use", "part": {"tool": "write",
                                        "state": {"status": "error", "error": "e"}}}
    lines = [{"type": "tool_use", "part": "x"},
             {"type": "tool_use", "part": {"tool": "invalid", "state": {"input": "s"}}},
             *[e for _ in range(20) for e in ({"type": "step_start"}, bad)]]
    events = tmp_path / "events.jsonl"
    script = ("import json, sys, time\n"
              f"lines = {json.dumps([json.dumps(e) for e in lines])}\n"
              "for line in lines:\n    print(line, flush=True)\n"
              "time.sleep(60)\n")
    watch = oc.LoopWatch(20)
    with open(events, "w") as out:
        code = oc.run_watched([sys.executable, "-c", script], 30, str(events), watch,
                              poll=0.2, stdout=out)
    assert code == 128 + signal.SIGTERM and watch.tripped["repeats"] == 20



def test_a_session_ended_at_the_tool_budget_is_a_normal_end(fake, capsys, monkeypatch,
                                                            tmp_path):
    run, out, repo, data = fake
    monkeypatch.setenv("FAKE_PROMPT", str(tmp_path / "prompt.txt"))
    assert run("budget", "--tool-budget", "3", "--tool-warn", "1", "--budget-override") == 0
    s = _summary(capsys)
    assert s["failures"] == [] and not s["is_error"]
    assert s["tool_budget"]["ended"] and s["tool_budget"]["reached"]
    assert s["tool_budget"]["tool_events"] == 3 and s["opencode_exit_code"] == 1
    assert s["ended_by"] == "tool_budget" and s["tool_budget"]["ended_verified"]
    assert s["tool_budget_override"] == {"budget": 3, "warn": 1}
    # the agent's prompt states the budget (prompts/core.md): nothing is added
    assert (tmp_path / "prompt.txt").read_text() == "Design."


@pytest.mark.parametrize("prompt", ["Design version 2 of your rule.", "a  b", "--x \"y\"\nz"])
def test_the_message_arrives_as_it_is(prompt):
    """OpenCode quotes an argument with a space; the words come back exact."""
    words = oc.message_args(prompt)
    assert not any(" " in w for w in words)
    assert " ".join(f'"{w}"' if " " in w else w for w in words) == prompt


def test_the_budget_is_on_by_default_and_0_switches_it_off(fake, capsys):
    run, out, repo, data = fake
    assert run("ok") == 0
    s = _summary(capsys)
    assert s["tool_budget"]["budget"] == oc.TOOL_BUDGET and s["failures"] == []
    assert run("ok", "--tool-budget", "0", "--budget-override") == 0
    assert "tool_budget" not in _summary(capsys)


def test_a_plugin_that_did_not_load_fails_the_run(fake, capsys):
    """No state file from the plugin: the session ran without its budget."""
    run, out, repo, data = fake
    (out / oc.TOOL_BUDGET_STATE).parent.mkdir(parents=True, exist_ok=True)
    (out / oc.TOOL_BUDGET_STATE).write_text('{"ended": true}')  # an old one goes
    assert run("noplugin") != 0
    s = _summary(capsys)
    assert any("plugin did not load" in f for f in s["failures"])


@pytest.mark.parametrize("flags", [("--tool-budget", "50"), ("--tool-warn", "5"),
                                   ("--tool-budget", "x")])
def test_a_budget_other_than_the_prompts_is_refused(fake, flags):
    run, out, repo, data = fake
    with pytest.raises(SystemExit):
        run("ok", *flags)


PLUGIN = Path(__file__).resolve().parents[1] / "policy_finder/opencode_plugins/tool-budget.js"
PLUGIN_CHECK = """
import fs from "node:fs"
const mod = await import(process.argv[2])
const aborted = []
const hooks = await mod.default.server({ client: { session: { abort: async (o) => aborted.push(o) } } })
const call = async (tool, fail) => {
  await hooks["tool.execute.before"]({ tool, sessionID: "s", callID: "c" }, { args: {} })
  if (fail) return null
  const out = { title: "", output: "ok", metadata: {} }
  await hooks["tool.execute.after"]({ tool, sessionID: "s", callID: "c", args: {} }, out)
  return out.output
}
const seen = []
for (const [tool, fail] of [["read"], ["bash"], ["invalid", true], ["bash"], ["read"], ["write"]])
  seen.push(await call(tool, fail))
let error = null
try { await call("bash") } catch (e) { error = e.message }
await new Promise((r) => setTimeout(r, 500))
console.log(JSON.stringify({ seen, error, aborted,
  state: JSON.parse(fs.readFileSync(process.env.PF_TOOL_BUDGET_STATE, "utf8")) }))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="no node")
def test_the_tool_budget_plugin(tmp_path):
    """The plugin's hooks as OpenCode calls them (Levin's decisions of
    2026-11-29): every call counts, a failing one and `invalid` too; the
    reminder on the result of the call that leaves PF_TOOL_WARN (here that
    call fails, so the next successful result carries it); the call past the
    budget refused with the end text, then the session ended."""
    (tmp_path / "tool-budget.mjs").write_text(PLUGIN.read_text())
    (tmp_path / "check.mjs").write_text(PLUGIN_CHECK)
    env = {**os.environ, "PF_TOOL_BUDGET": "6", "PF_TOOL_WARN": "3",
           "PF_TOOL_BUDGET_STATE": str(tmp_path / "state.json")}
    result = subprocess.run(["node", str(tmp_path / "check.mjs"),
                             str(tmp_path / "tool-budget.mjs")], env=env,
                            capture_output=True, text=True, check=True)
    r = json.loads(result.stdout)
    assert r["seen"][:2] == ["ok", "ok"] and r["seen"][2] is None
    # the failed third call left 3; the fourth, successful, carries the reminder
    assert r["seen"][3] == "ok\n\n2 tool calls left. Finish the rule and your notes now."
    assert r["seen"][4:] == ["ok", "ok"]
    assert r["error"] == "No tool calls left. The session ends here."
    assert r["aborted"] == [{"path": {"id": "s"}}]
    assert r["state"]["calls"] == 6 and r["state"]["refused"] == 1 and r["state"]["ended"]
    assert r["state"]["tools"] == {"read": 2, "bash": 2, "invalid": 1, "write": 1}


def test_the_reminder_text_at_the_default():
    text = PLUGIN.read_text()
    assert ' left. Finish the rule and your notes now.`' in text
    assert '"No tool calls left. The session ends here."' in text
