"""Run a policy-finder agent with OpenCode, inside its container (harness opencode).

agent_runner.py passes this file's source to the container as `python3 -c`, so
it runs with the container's environment: the endpoint's key in `--key-env`
(OPENROUTER_API_KEY: the spawner's token for project algoinst_oc) and the
egress proxy in HTTPS_PROXY. It needs nothing of Docker or the spawner: any
backend that starts it in the export with OpenCode installed can use it.

1. writes a salted hash of the key to <out>/../.key_hash.json, so that the
   pipeline can find the key in what it copies without being given it
   (agent_runner.scrub);
2. with `--usage-url` (OpenRouter's key endpoint), reads the key's usage
   and credit limit (three tries), warns when the key has no limit or they
   cannot be read, and refuses to start (exit 3) once the usage is at
   `--max-usage` USD, when the key is at its credit limit (nothing remaining)
   or, with `--require-key-limit`, when the key has no numeric limit;
   without it (a local server), nothing is read and nothing but the model
   server is called;
3. runs `opencode run --agent policy-finder --format json` on the prompt in
   the repo (the export, whose .opencode/ holds the model and the agent),
   its JSON events to <out>/events.jsonl, its stderr to <out>/stderr.log,
   killed with its process group after `--timeout` seconds (below the
   container's, so that this runner always gets to the redaction), or
   stopped early (TERM to the group) once `--loop-limit` consecutive tool
   calls failed alike, the same tool with the same error text (LoopWatch: an
   agent that loops on a failing call would otherwise hold its generation to
   the time limit);
4. exports the session (`opencode export`, the transcript with every
   message's tokens and cost, `--export-timeout`) to <out>/session.json;
5. reads the key's usage again: the difference is what OpenRouter billed
   while the agent ran, every other run on the same key at the time
   included;
6. records how the session ended (`ended_by`): it finished, ended in an
   error, or was ended by a limit (LIMITS: the tool budget, the loop guard,
   the time limit, a context overflow OpenCode did not recover from, a step
   cut at the output limit). A limit is no failure: the session is judged by
   what it wrote (the notes and the rule, checked by the pipeline). It
   decides whether the run itself failed (`failures`): when OpenCode exited
   non-zero or the session ended in an error, other than at a limit, the
   agent did not load (OpenCode's fallback to its default agent), or the
   session used another model than the export's config names; a failed run
   exits non-zero (4 when OpenCode itself exited 0);
7. in any case (`finally`): with `--kill-strays` (passed by the spawner's
   start path only, where every other process in the container is the
   agent's), kills what OpenCode's tools left running; copies OpenCode's
   logs to the out folder, replaces the key wherever this run wrote it (the
   out folder, the version's write folders; a read-only file is made
   writable first, and a file that still cannot be rewritten fails the run,
   so that its notes are not collected) and deletes OpenCode's logs and
   database in the home, which hold the same transcript unredacted;
8. prints one JSON line, the summary agent_runner.py reads, with the key
   redacted: the report (the final turn's last assistant text), tokens,
   OpenCode's cost (its own price catalogue, not OpenRouter's bill), the
   models, the usage difference and the failures.

What this protects against: accidental copies of the literal key. The
redaction is an exact byte match (a base64 copy, or one split by a space, is
not found), and nothing stops an agent from printing its environment into
the model's context; with the key and a shell, an agent can also call any
model through openrouter.ai, past the provider pin and the cap above. The
control is a dedicated key with a credit limit set at OpenRouter, which
unattended use requires.

Usage (in the container):
    python3 -c "<source>" <prompt> --title T --out DIR --repo DIR
        [--write-dir REL ...] [--key-env NAME] [--usage-url URL [--max-usage USD]]
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.request

KEY_ENV = "OPENROUTER_API_KEY"
#: OpenRouter's endpoint for a key's usage (agent_runner.py passes it)
KEY_URL = "https://openrouter.ai/api/v1/key"
REDACTED = "[redacted]"
#: The salted hash of the key, in the run's home beside the out folder
KEY_HASH = ".key_hash.json"
#: OpenCode's data folder in the run's home (its database and logs)
DATA = os.path.expanduser("~/.local/share/opencode")
#: Consecutive tool calls failing alike (the same tool, the same error text)
#: that stop a run (--loop-limit). Real loops ran 64 to 684 calls; no other
#: run of the DAIS campaigns repeated a failing call more than 5 times before
#: it changed course. OpenCode's own `doom_loop` check does not catch them:
#: it compares the last 3 tool calls of one assistant message, with identical
#: input, and these agents make one call per message, its input varying.
LOOP_LIMIT = 20
#: ... spread over at least this many steps: one step's parallel calls that
#: fail alike (25 reads denied with the same text) are not a loop
LOOP_MIN_STEPS = 3


#: The tool budget's state file in the out folder (the plugin writes it)
TOOL_BUDGET_STATE = "tool_budget.json"
#: The tool budget (Levin, 2026-11-29): the calls a session may make, the
#: same for every model and mode, and the calls left at the reminder. The
#: open-weight prompt states these numbers (build_prompts.py checks that it
#: does), so the runner refuses others unless --budget-override is given,
#: which the summary records (tests, checks). Known and accepted: the plugin
#: counts calls as OpenCode starts them, so the parallel calls of one step
#: that pass the budget end the session at once.
TOOL_BUDGET = 100
TOOL_WARN = 10


#: The prompt's file in the out folder: OpenCode reads it on stdin. OpenCode
#: 1.19.6's `run` wraps a message argument that holds a space in double
#: quotes (cli/cmd/run.ts), so a prompt passed as an argument arrived as
#: `"Design your rule."`, and words passed one by one fail on a number
#: (yargs makes `2` a number). With no message argument, the message is the
#: text on stdin as it is.
PROMPT_FILE = "prompt.txt"


def tool_budget_record(path, events_path):
    """The plugin's state (calls counted, reminded at, refused, ended) and the
    tool calls in the event stream, a check of the plugin's count. The
    plugin writes its state when it loads, so no state means it did not load
    (a harness failure: failures). The agent can write the state file (it
    runs as the same user), so `ended` is believed only when the runner's
    own event stream shows the budget's calls (`ended_verified`)."""
    try:
        with open(path) as f:
            state = json.load(f)
        if not isinstance(state, dict):
            raise ValueError(state)
    except (OSError, ValueError):
        state = {"error": "no state from the tool-budget plugin (not loaded?)"}
    seen = 0
    try:
        with open(events_path, errors="replace") as f:
            for line in f:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("type") == "tool_use":
                    seen += 1
    except OSError:
        pass
    state["tool_events"] = seen
    state["reached"] = bool(state.get("budget")) and state.get("calls", 0) >= state["budget"]
    state["ended_verified"] = bool(state.get("ended")) and bool(state.get("budget")) and (
        seen >= state["budget"])
    return state


class LoopWatch:
    """Counts consecutive tool calls that failed alike, from OpenCode's
    `--format json` events: `tool_use` events with status `error`, the same
    tool and the same error text, or calls of OpenCode's tool `invalid` (a
    call of a tool the agent does not have, recorded as `completed`), the
    same error text. A call with invalid arguments arrives as status `error`.
    Any other tool result (a success, another error) starts the count anew;
    text and steps between calls do not count.
    `tripped`: {tool, error, repeats, steps} once the count reaches `limit`
    (0: never) over at least LOOP_MIN_STEPS steps.
    """

    def __init__(self, limit):
        self.limit, self.key, self.count, self.tripped = limit, None, 0, None
        self.step, self.steps = 0, set()

    def feed(self, event):
        """Count one event; the trip record once the limit is reached."""
        if isinstance(event, dict) and event.get("type") == "step_start":
            self.step += 1
        if not isinstance(event, dict) or event.get("type") != "tool_use":
            return self.tripped
        part = event.get("part") or {}
        state = part.get("state") or {}
        if state.get("status") == "error":
            key = (part.get("tool"), str(state.get("error")))
        elif part.get("tool") == "invalid":
            key = ("invalid", str((state.get("input") or {}).get("error")
                                  or state.get("output")))
        else:
            key = None
        if key is None:
            self.key, self.count, self.steps = None, 0, set()
        else:
            if key != self.key:
                self.count, self.steps = 0, set()
            self.count += 1
            self.steps.add(self.step)
            self.key = key
        if (self.limit and self.count >= self.limit
                and len(self.steps) >= LOOP_MIN_STEPS and not self.tripped):
            self.tripped = {"tool": self.key[0], "error": self.key[1][:500],
                            "repeats": self.count, "steps": len(self.steps)}
        return self.tripped


def session_id(events_path):
    """The session id of the first event that names one."""
    try:
        with open(events_path, errors="replace") as f:
            for line in f:
                try:
                    sid = json.loads(line).get("sessionID")
                except (json.JSONDecodeError, AttributeError):
                    continue
                if sid:
                    return sid
    except OSError:
        pass
    return None


def _texts(message, synthetic=None):
    """A message's text parts joined; `synthetic` True or False keeps only
    those parts (OpenCode marks the text it inserts itself)."""
    return "\n".join(
        p.get("text", "") for p in message.get("parts") or []
        if p.get("type") == "text"
        and (synthetic is None or bool(p.get("synthetic")) == synthetic))


def _compaction_summary(info):
    """OpenCode's summary of a compacted session (compaction.ts: an assistant
    message of the compaction agent, `summary: true`)."""
    return bool(info.get("summary")) or info.get("mode") == "compaction" or (
        info.get("agent") == "compaction")


def _new_prompt(message, prompts):
    """Whether a user message starts a turn: not one OpenCode inserts when it
    compacts a session (compaction.ts, 1.19.6): the marker with a
    `compaction` part, the "Continue if you have next steps" message (its
    text part `synthetic`), or the replay of an earlier prompt after an
    overflow (a copy of its parts, unmarked)."""
    parts = message.get("parts") or []
    if any(p.get("type") == "compaction" for p in parts):
        return False
    text = _texts(message, synthetic=False)
    if not text.strip():
        return False
    return text not in prompts


def _ending(turn):
    """How the final turn ended: `text` (its last message has text),
    `empty_after_tool_call`, `tool_call`, `error`, `empty` or `none`."""
    if not turn:
        return "none"
    last = turn[-1]
    if (last.get("info") or {}).get("error"):
        return "error"
    if _texts(last).strip():
        return "text"
    if any(p.get("type") == "tool" for p in last.get("parts") or []):
        return "tool_call"
    if len(turn) > 1 and any(p.get("type") == "tool" for p in turn[-2].get("parts") or []):
        return "empty_after_tool_call"
    return "empty"


def summarize(session):
    """Report, tokens, cost and models of an exported session.

    The report is the last non-empty assistant text of the final turn (the
    assistant messages after the last prompt): a model may end on an empty
    message after a tool call, and its report is the text before it. The
    messages OpenCode inserts when it compacts a long session (the marker,
    the summary, the "Continue" prompt or a replay of the prompt) neither
    start a turn nor are a report. `final_error` is the final assistant
    message's error, if it ended in one (the summary's too: a compaction that
    failed); an interim text ("Let me look at ...") followed by an error is no
    report. `ended_on` and `report_chars` record how the turn ended, so that
    an interim text taken for a report can be found afterwards.
    """
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0,
              "cache_write": 0}
    cost, models, steps, tools, errors = 0.0, set(), 0, 0, []
    final, turn, prompts, compactions, length_stops = None, [], set(), 0, 0
    for message in session.get("messages", []):
        info = message.get("info") or {}
        if info.get("role") == "user":
            if _new_prompt(message, prompts):
                prompts.add(_texts(message, synthetic=False))
                turn = []
            continue
        if info.get("role") != "assistant":
            continue
        final = message
        if info.get("finish") == "length":
            length_stops += 1  # the step ran out of output tokens mid-way
        if _compaction_summary(info):
            compactions += 1
        else:
            turn.append(message)
        t = info.get("tokens") or {}
        cache = t.get("cache") or {}
        tokens["input"] += t.get("input") or 0
        tokens["output"] += t.get("output") or 0
        tokens["reasoning"] += t.get("reasoning") or 0
        tokens["cache_read"] += cache.get("read") or 0
        tokens["cache_write"] += cache.get("write") or 0
        cost += info.get("cost") or 0
        if info.get("modelID"):
            models.add(f"{info.get('providerID')}/{info['modelID']}")
        if info.get("error"):
            errors.append(json.dumps(info["error"])[:2000])
        parts = message.get("parts") or []
        steps += sum(1 for p in parts if p.get("type") == "step-finish")
        tools += sum(1 for p in parts if p.get("type") == "tool")
    report, final_error = "", None
    for message in turn:
        text = _texts(message)
        if text.strip():
            report = text
    if final is not None:
        final_error = (final.get("info") or {}).get("error")
    final_finish = final and (final.get("info") or {}).get("finish")
    return {"result": report, "tokens": tokens, "cost_catalog_usd": round(cost, 6),
            "models": sorted(models), "steps": steps, "tool_calls": tools,
            "errors": errors, "final_error": final_error,
            "ended_on": _ending(turn), "report_chars": len(report.strip()),
            "compactions": compactions, "length_stops": length_stops,
            "final_finish": final_finish,
            "agent": (session.get("info") or {}).get("agent")}


#: OpenCode's warning when the agent named with --agent does not load: it
#: then runs its default agent, without our definition
AGENT_FALLBACK = "Falling back to default agent"


#: OpenCode 1.19.6 caps a request's output (reasoning included) at 32,000
#: tokens (provider/transform.ts OUTPUT_TOKEN_MAX), whatever the model's
#: `limit.output`; this variable raises the cap (its flag.ts outputTokenMax)
OUTPUT_CAP_ENV = "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"


def configured_output_limit(repo):
    """The output limit the export's OpenCode config gives its model, or None."""
    try:
        with open(os.path.join(repo, ".opencode", "opencode.json")) as f:
            conf = json.load(f)
        provider, _, model = conf["model"].partition("/")
        return int(conf["provider"][provider]["models"][model]["limit"]["output"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def configured_model(repo):
    """The model the export's OpenCode config names (`<provider>/<model>`)."""
    try:
        with open(os.path.join(repo, ".opencode", "opencode.json")) as f:
            return json.load(f).get("model")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def last_event_error(events_path):
    """The error of an `error` event after the last finished step, if any."""
    error = None
    try:
        with open(events_path, errors="replace") as f:
            for line in f:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "error":
                    error = json.dumps(event.get("error"))[:2000]
                elif event.get("type") == "step_finish":
                    error = None
    except OSError:
        pass
    return error


#: The error OpenCode reports when a request passes the server's context
OVERFLOW = "ContextOverflowError"


def error_events(events_path):
    """[(timestamp, error name)] of the `error` events of a run."""
    out = []
    try:
        with open(events_path, errors="replace") as f:
            for line in f:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("type") == "error":
                    out.append((event.get("timestamp") or 0,
                                (event.get("error") or {}).get("name")))
    except OSError:
        pass
    return out


def overflow_attempt(errors, session):
    """{overflows, recovered} when the server refused a request past its
    context (an OVERFLOW error), else None. `recovered`: OpenCode completed a
    compaction after each overflow (its summary message, finished `stop`
    without an error) and went on. Either way the run is a failed attempt
    (failures): a session that recovered may stop on an interim text or on
    OpenCode's continuation prompt, with its work unfinished."""
    stamps = sorted(stamp for stamp, name in errors if name == OVERFLOW)
    if not stamps:
        return None
    # a compaction's completion (OpenCode starts it before it emits the error)
    done = sorted(
        ((m.get("info") or {}).get("time") or {}).get("completed") or 0
        for m in session.get("messages", [])
        if (m.get("info") or {}).get("role") == "assistant"
        and _compaction_summary(m.get("info") or {})
        and (m.get("info") or {}).get("finish") == "stop"
        and not (m.get("info") or {}).get("error"))
    recovered = True
    for stamp in stamps:
        later = [t for t in done if t >= stamp]
        if not later:
            recovered = False
            break
        done.remove(later[0])  # each overflow needs a compaction of its own
    return {"overflows": len(stamps), "recovered": recovered}


#: The limits that end a session (opencode_run --tool-budget, --loop-limit,
#: --timeout, the model's context and output limits): a session ended by one
#: is judged by what it wrote, like one that finished (Levin, 2026-11-29)
LIMITS = ("tool_budget", "loop_guard", "time_limit", "context_overflow", "output_limit")


def ended_by(summary, timed_out=False, overflow=None, loop=None):
    """How a session ended: one of LIMITS, `error` (it ended in an error) or
    `finished`. `overflow`: the run's overflow_attempt (a recovered one did
    not end the session); `loop`: LoopWatch's record of a run it stopped.
    A final error other than an overflow is `error`, also after an earlier
    overflow, so that an endpoint failure at the end is not taken for a
    limit (agent_apptainer.endpoint_trouble reads it)."""
    if (summary.get("tool_budget") or {}).get("ended_verified"):
        return "tool_budget"
    if loop:
        return "loop_guard"
    if timed_out:
        return "time_limit"
    final = summary.get("final_error")
    if final and (final.get("name") if isinstance(final, dict) else None) != OVERFLOW:
        return "error"
    if overflow and not overflow["recovered"]:
        return "context_overflow"
    if summary.get("final_finish") == "length":
        return "output_limit"
    if summary.get("final_error"):
        return "error"
    return "finished"


def failures(summary, code, stderr, expected_model, event_error, agent="policy-finder",
             ended="finished"):
    """Why a run failed: [] when it did not. `ended`: ended_by. At a limit,
    what the limit causes (OpenCode's exit code after the stop, the final
    message's error, an error event at the end) is no failure, nor is a
    session without a report anywhere: the pipeline judges the notes and the
    rule. The failures that remain are the harness's (OpenCode crashed, the
    agent or the model was not the export's) and a session that ended in an
    error, which agent_apptainer.endpoint_trouble may put down to the model
    server."""
    out = []
    if ended not in LIMITS:
        if code != 0:
            out.append(f"OpenCode exited with {code}")
        if summary.get("final_error"):
            out.append("the session ended in an error: "
                       + json.dumps(summary["final_error"])[:500])
        if event_error:
            out.append(f"OpenCode reported an error at the end: {event_error[:500]}")
    if AGENT_FALLBACK in stderr:
        out.append(f"the agent {agent} did not load: OpenCode fell back to its default")
    if summary.get("agent") and summary["agent"] != agent:
        out.append(f"the session ran agent {summary['agent']}, not {agent}")
    if (summary.get("tool_budget") or {}).get("error"):
        out.append("the tool budget's plugin did not load (no state file): the "
                   "session ran without its budget")
    if not expected_model:
        out.append("the export's OpenCode config names no model")
    elif summary.get("models") != [expected_model]:
        out.append(f"the session used {summary.get('models')}, not {expected_model}")
    return out


def redact_file(path, secret):
    """Replace `secret` in a text file; True when it was there."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return False
    needle = secret.encode()
    if not needle or needle not in data:
        return False
    with open(path, "wb") as f:  # an OSError here: the caller records it
        f.write(data.replace(needle, REDACTED.encode()))
    return True


def redact_text(text, secret):
    return text.replace(secret, REDACTED) if secret else text


def redact_tree(root, secret, errors=None):
    """Redact every file under `root`; return the paths that held it. A file
    that cannot be rewritten is listed in `errors` and the walk goes on."""
    hits = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            try:
                if redact_file(path, secret):
                    hits.append(path)
            except OSError as e:
                if errors is not None:
                    errors.append(f"{path}: {e.strerror or e}")
    return hits


def key_info(url, key_env=KEY_ENV, tries=3, wait=5):
    """The key's `usage`, `limit` and `limit_remaining` (USD), or None after
    `tries` failed reads (a network blip is not an unknown usage)."""
    key = os.environ.get(key_env, "")
    if not key or not url:
        return None
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode())["data"]
            return {"usage": float(data["usage"]), "limit": data.get("limit"),
                    "limit_remaining": data.get("limit_remaining")}
        except Exception:  # noqa: BLE001 - any failure: try again, then unknown
            if attempt + 1 < tries:
                time.sleep(wait)
    return None


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def own_pid_namespace(proc="/proc", ppid=None):
    """The guard of kill_strays: this runner is the direct child of PID 1 and
    PID 1 is docker's init (docker-init or tini, the spawner's `--init`).
    The guard alone does not decide that every other process is the agent's:
    kill_strays also needs --kill-strays, which only the spawner passes."""
    try:
        with open(os.path.join(proc, "1", "cmdline"), "rb") as f:
            init = f.read().split(b"\0")[0].decode(errors="replace")
    except OSError:
        return False
    ppid = os.getppid() if ppid is None else ppid
    return ppid == 1 and os.path.basename(init) in ("docker-init", "tini")


def kill_strays(enabled, proc="/proc", kill=os.kill, wait=2.0, ppid=None):
    """Kill what OpenCode's tools left running (a child in its own session
    survives the kill of the process group), when `enabled` (--kill-strays:
    the spawner's container, where every other process is the agent's) and
    the guard matches. Waits up to `wait` seconds for them to go.

    Returns {"enabled", "guard_matched", "killed"}: `killed` 0 with
    `enabled` False means it never looked."""
    out = {"enabled": bool(enabled), "guard_matched": False, "killed": 0}
    if not enabled:
        return out
    out["guard_matched"] = own_pid_namespace(proc, ppid)
    if not out["guard_matched"]:
        return out
    me, victims = os.getpid(), []
    for entry in os.listdir(proc):
        if not entry.isdigit() or int(entry) in (1, me):
            continue
        try:
            kill(int(entry), signal.SIGKILL)
            victims.append(entry)
        except OSError:
            pass
    out["killed"] = len(victims)
    deadline = time.time() + wait
    while victims and time.time() < deadline:
        victims = [v for v in victims if os.path.exists(os.path.join(proc, v))]
        if victims:
            time.sleep(0.1)
    return out


def key_hash(secret, salt=None):
    """A salted hash of the key: lets the pipeline find the key in what it
    copies (agent_runner.scrub) without being given the key."""
    salt = salt or os.urandom(16).hex()
    digest = hashlib.sha256((salt + secret).encode()).hexdigest()
    return {"salt": salt, "sha256": digest, "length": len(secret)}


def run_bounded(argv, timeout, **kwargs):
    """Run `argv` in its own process group; kill the group at `timeout`.

    Returns the exit code, or None when it was killed.
    """
    proc = subprocess.Popen(argv, start_new_session=True, **kwargs)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return None


def run_watched(argv, timeout, events_path, watch, poll=2.0, grace=15.0, **kwargs):
    """run_bounded, watching the events `argv` writes to `events_path`: once
    `watch` (LoopWatch) trips, TERM to the process group (KILL after `grace`
    seconds). Returns the exit code (128 + the signal when one ended it), or
    None when the time limit killed it."""
    proc = subprocess.Popen(argv, start_new_session=True, **kwargs)
    deadline = time.monotonic() + timeout
    pos, buf = 0, b""
    while True:
        try:
            code = proc.wait(timeout=max(0.0, min(poll, deadline - time.monotonic())))
            return 128 - code if code < 0 else code
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() >= deadline:
            _killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return None
        try:
            with open(events_path, "rb") as f:
                f.seek(pos)
                buf += f.read()
                pos = f.tell()
        except OSError:
            continue
        *lines, buf = buf.split(b"\n")
        for line in lines:
            try:
                watch.feed(json.loads(line))
            except Exception:  # noqa: BLE001 - a malformed event is ignored
                continue
        if watch.tripped:
            _killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                _killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = proc.returncode
            return 128 - code if code < 0 else code


def _killpg(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def scrub(args, secret, summary):
    """Redact the key everywhere this run wrote it, copy and drop OpenCode's
    own logs and database. Runs whatever happened before (`finally`)."""
    summary["stray_processes"] = kill_strays(args.kill_strays)
    for log in glob.glob(os.path.join(DATA, "log", "*.log")):
        try:
            shutil.copy(log, os.path.join(args.out, "opencode-" + os.path.basename(log)))
        except OSError:
            pass
    errors = []
    hits = redact_tree(args.out, secret, errors)
    for rel in args.write_dir:
        hits += redact_tree(os.path.join(args.repo, rel), secret, errors)
    remaining = []
    for error in errors:
        path = error.rsplit(": ", 1)[0]
        try:
            # a file the agent made read-only: make it writable, then again
            os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
            if redact_file(path, secret):
                hits.append(path)
        except OSError as e:
            remaining.append(f"{path}: {e.strerror or e}")
    summary["key_redacted_in"] = hits
    if remaining:
        summary["redaction_errors"] = remaining
    for path in glob.glob(os.path.join(DATA, "opencode.db*")) + glob.glob(
            os.path.join(DATA, "log", "*")):
        try:
            os.remove(path)
        except OSError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--write-dir", action="append", default=[])
    ap.add_argument("--key-env", default=KEY_ENV)
    ap.add_argument("--usage-url")
    ap.add_argument("--max-usage", type=float)
    ap.add_argument("--require-key-limit", action="store_true",
                    help="refuse to start when the key has no credit limit")
    ap.add_argument("--timeout", type=float, default=6600,
                    help="seconds for `opencode run`, below the container's")
    ap.add_argument("--export-timeout", type=float, default=300)
    ap.add_argument("--tool-budget", type=int, default=TOOL_BUDGET,
                    help="tool calls the session may make (0: no budget); the "
                    "plugin opencode_plugins/tool-budget.js counts and enforces it")
    ap.add_argument("--tool-warn", type=int, default=TOOL_WARN,
                    help="the calls left at which the agent is told to wrap up")
    ap.add_argument("--budget-override", action="store_true",
                    help="allow a budget other than the prompt's TOOL_BUDGET and "
                    "TOOL_WARN (tests, checks; recorded in the summary)")
    ap.add_argument("--loop-limit", type=int, default=LOOP_LIMIT,
                    help="stop the run after this many consecutive tool calls "
                    "failing alike (0: never)")
    ap.add_argument("--kill-strays", action="store_true",
                    help="kill every other process after OpenCode (the spawner's "
                    "container only, where all of them are the agent's)")
    args = ap.parse_args(argv)
    if (args.tool_budget, args.tool_warn) != (TOOL_BUDGET, TOOL_WARN) and not (
            args.budget_override):
        ap.error(f"--tool-budget {args.tool_budget} --tool-warn {args.tool_warn}: the "
                 f"prompt states {TOOL_BUDGET} and {TOOL_WARN}; --budget-override "
                 "allows others")
    os.makedirs(args.out, exist_ok=True)
    secret = os.environ.get(args.key_env, "")
    if secret:
        # beside the transcripts, not among them: the pipeline's scrub reads it
        with open(os.path.join(os.path.dirname(os.path.abspath(args.out)),
                               KEY_HASH), "w") as f:
            json.dump(key_hash(secret), f)
    summary = {"harness": "opencode"}
    if args.budget_override:
        summary["tool_budget_override"] = {"budget": args.tool_budget,
                                           "warn": args.tool_warn}
    info = key_info(args.usage_url, args.key_env)
    before = info and info["usage"]
    summary["key_usage_before"] = before
    if args.usage_url:
        summary["key_limit"] = info and info["limit"]
        summary["key_limit_remaining"] = info and info["limit_remaining"]
        if info is None:
            summary["warnings"] = ["the key's usage and credit limit could not be "
                                   "read from OpenRouter"]
        elif info["limit"] is None:
            summary["warnings"] = ["the key has no credit limit at OpenRouter: a "
                                   "dedicated key with a limit is required for "
                                   "unattended use"]
    stop = None
    remaining = info and info["limit_remaining"]
    if args.usage_url and args.max_usage is not None and (
            before is None or before >= args.max_usage):
        stop = (f"key usage {before} USD is unknown or at the cap of "
                f"{args.max_usage} USD: not started")
    elif args.usage_url and _number(remaining) and remaining <= 0:
        stop = (f"the key is at its credit limit at OpenRouter ({remaining} USD "
                "remaining): not started")
    elif args.usage_url and args.require_key_limit and (
            not info or not _number(info["limit"])):
        stop = ("the key has no numeric credit limit at OpenRouter (or it is "
                "unknown): not started")
    if stop:
        summary.update(is_error=True, budget_exhausted=True, exit_code=3, result="",
                       error=stop)
        print(redact_text(json.dumps(summary), secret), flush=True)
        return 3
    events = os.path.join(args.out, "events.jsonl")
    budget_path = os.path.join(args.out, TOOL_BUDGET_STATE)
    if os.path.lexists(budget_path):
        os.remove(budget_path)  # only this session's plugin may write it
    code = 1
    try:
        started = time.time()
        prompt_path = os.path.join(args.out, PROMPT_FILE)
        with open(prompt_path, "w") as f:
            f.write(args.prompt)
        with open(events, "w") as out, open(os.path.join(args.out, "stderr.log"),
                                            "w") as err, open(prompt_path) as prompt_in:
            # the model's own output limit, not OpenCode's 32,000-token cap
            opencode_env = dict(os.environ)
            output_limit = configured_output_limit(args.repo)
            if output_limit:
                opencode_env[OUTPUT_CAP_ENV] = str(output_limit)
            summary["output_limit"] = output_limit
            if args.tool_budget > 0:
                # the plugin (export_instance: .opencode/plugins/tool-budget.js);
                # the prompt states the budget (prompts/core.md)
                opencode_env.update(PF_TOOL_BUDGET=str(args.tool_budget),
                                    PF_TOOL_WARN=str(args.tool_warn),
                                    PF_TOOL_BUDGET_STATE=budget_path)
            watch = LoopWatch(args.loop_limit)
            code = run_watched(
                ["opencode", "run", "--agent", "policy-finder", "--format", "json",
                 "--title", args.title],
                args.timeout, events, watch, cwd=args.repo, stdin=prompt_in, stdout=out,
                stderr=err, env=opencode_env)
        summary["seconds"] = round(time.time() - started)
        summary["tool_loop"] = watch.tripped
        if args.tool_budget > 0:
            summary["tool_budget"] = tool_budget_record(budget_path, events)
        if code is None:
            summary["timed_out"] = True
            code = 124
        sid = session_id(events)
        summary["session_id"] = sid
        session_path = os.path.join(args.out, "session.json")
        if sid:
            with open(session_path, "w") as f:
                run_bounded(["opencode", "export", sid], args.export_timeout,
                            cwd=args.repo, stdout=f, stderr=subprocess.DEVNULL)
        try:
            with open(session_path) as f:
                summary.update(summarize(json.load(f)))
        except (OSError, ValueError, AttributeError, TypeError):
            summary.update(result="", errors=["no session export"])
        if args.usage_url:
            time.sleep(10)  # OpenRouter books a request's cost after it ends
            after = key_info(args.usage_url, args.key_env)
            summary["key_usage_after"] = after and after["usage"]
            if before is not None and after is not None:
                # every other run on the key in the meantime included
                summary["key_usage_delta_usd"] = round(after["usage"] - before, 6)
        try:
            with open(os.path.join(args.out, "stderr.log"), errors="replace") as f:
                stderr = f.read()
        except OSError:
            stderr = ""
        event_error = last_event_error(events)
        try:
            with open(session_path) as f:
                session = json.load(f)
        except (OSError, ValueError):
            session = {}
        overflow = overflow_attempt(error_events(events), session)
        summary["overflow"] = overflow
        summary["ended_by"] = ended_by(summary, summary.get("timed_out", False),
                                       overflow, watch.tripped)
        why = failures(summary, code, stderr, configured_model(args.repo),
                       event_error, ended=summary["ended_by"])
    except Exception as e:  # noqa: BLE001 - the runner's own failure fails the run
        why = [f"the runner failed: {type(e).__name__}: {e}"]
        code = code or 1
    finally:
        scrub(args, secret, summary)
    if summary.get("redaction_errors"):
        # the key may remain in a write folder: its notes are not collected
        why = [*why, "the key could not be redacted in: "
               + "; ".join(summary["redaction_errors"])[:500]]
    summary["opencode_exit_code"] = code
    if summary.get("ended_by") in LIMITS and not why:
        # a limit ended the session (OpenCode exits 1 after an abort, 124 at the
        # time limit): the pipeline judges what it wrote
        code = 0
    summary["failures"] = why
    summary["is_error"] = bool(why)
    # a failed session fails the run, whatever OpenCode's own exit code
    code = code or (4 if why else 0)
    summary["exit_code"] = code
    print(redact_text(json.dumps(summary), secret), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
