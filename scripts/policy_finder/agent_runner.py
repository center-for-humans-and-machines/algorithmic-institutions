"""What a policy-finder agent run needs besides its process (agent_apptainer.py).

The agent is OpenCode against the job's own model server, run by
opencode_run.py inside the agent image: `command` passes the runner's source
as `python3 -c`, with the prompt, the run's output folder in its home and the
write folders; `runner_options` adds the runner's own limits. The runner
exports the session, prints a summary line (`parse_result`) and writes the
session's transcripts to `opencode/` in the run's home (`transcripts`).

A run is a folder `<PF_AGENT_ROOT>/<id>` (default $PF_RUNS/agent_runs, see
agent_apptainer.py) with the run's home in `home/`. At most PF_AGENT_SLOTS
agents run at once across all pipelines (`slot`: lock files under
`<PF_RUNS>/locks`). `scrub` redacts the model server's key, found by the
runner's salted hash, from a run's files, for a run whose runner did not get
to its own redaction.
"""

import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import time
from pathlib import Path

#: The export's mount point in the container, and the run's home there
REPO = "/opt/algorithmic-institutions"
HOME = "/home/claude"
SLOTS = int(os.environ.get("PF_AGENT_SLOTS", "4"))
CPUS = float(os.environ.get("PF_AGENT_CPUS", "2"))
MEMORY_MB = int(os.environ.get("PF_AGENT_MEMORY_MB", "4096"))
TIMEOUT = int(os.environ.get("PF_AGENT_TIMEOUT", "7200"))
#: The in-container runner, and where it writes in the home
OPENCODE_RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opencode_run.py")
OPENCODE_OUT = "opencode"
#: The runner's salted hash of the key, in the run's home (opencode_run.py)
KEY_HASH = ".key_hash.json"


class AgentError(Exception):
    pass


class EndpointError(AgentError):
    """A run that failed because the model server did (unreachable, server
    errors, time-outs): the job's fault, not the agent's; `record` is the
    run's record. The version stops as resumable (pipeline.py)."""

    def __init__(self, message, record=None):
        super().__init__(message)
        self.record = record or {}


def _env(name, default=None):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def root():
    """The folder of the agent runs."""
    path = _env("PF_AGENT_ROOT")
    if not path:
        pf_runs = _env("PF_RUNS")
        if not pf_runs:
            raise AgentError("set PF_AGENT_ROOT or PF_RUNS")
        path = os.path.join(pf_runs, "agent_runs")
    return Path(path)


def run_dir(run_id):
    if not re.fullmatch(r"apt-\d+", str(run_id)):
        raise AgentError(f"not an apptainer agent run: {run_id!r}")
    return root() / str(run_id)


def run_home(run_id):
    """The run's home as seen here."""
    return str(run_dir(run_id) / "home")


@contextlib.contextmanager
def slot(lock_dir, slots=None):
    """Hold one of `slots` agent slots (flock; freed when the process dies)."""
    slots = SLOTS if slots is None else slots
    os.makedirs(lock_dir, exist_ok=True)
    while True:
        for i in range(slots):
            handle = open(os.path.join(lock_dir, f"agent-{i}.lock"), "w")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(20)


def command(prompt, title="policy-finder", write_dirs=()):
    """The agent's command: opencode_run.py against the job's model server
    (export_instance.opencode_config with base_url), its key in
    PF_LLM_API_KEY."""
    with open(OPENCODE_RUN) as f:
        source = f.read()
    out = ["python3", "-c", source, prompt, "--title", title,
           "--out", f"{HOME}/{OPENCODE_OUT}", "--repo", REPO,
           "--key-env", "PF_LLM_API_KEY"]
    for d in write_dirs:
        out += ["--write-dir", d]
    return out


def opencode_time_limit(timeout=None):
    """OpenCode's own time limit (opencode_run.py --timeout): 600 s before
    the agent's time limit (PF_AGENT_TIMEOUT), so that the runner always gets
    to save, redact and report."""
    return max((TIMEOUT if timeout is None else timeout) - 600, 60)


def time_limits(timeout=None):
    """The limits a run ran under, for its record, and the model server's
    reasoning effort (PF_REASONING_EFFORT, set by the DAIS campaign job; None
    without one)."""
    timeout = TIMEOUT if timeout is None else timeout
    return {"time_limit_s": timeout, "opencode_time_limit_s": opencode_time_limit(timeout),
            "reasoning_effort": os.environ.get("PF_REASONING_EFFORT") or None,
            "tool_budget": int(os.environ.get("PF_TOOL_BUDGET", "").strip() or 100)}


def runner_options():
    """opencode_run.py's own limits, appended to `command`: OpenCode stops
    before the run's timeout (so the runner redacts), and the tool budget
    (PF_TOOL_BUDGET calls, PF_TOOL_WARN left at the warning)."""
    out = ["--timeout", str(opencode_time_limit())]
    # the tool budget (opencode_run.py: default 100 calls, the reminder at 10
    # left; PF_TOOL_BUDGET=0 switches it off)
    budget = os.environ.get("PF_TOOL_BUDGET", "").strip() or "100"
    warn = os.environ.get("PF_TOOL_WARN", "").strip() or "10"
    out += ["--tool-budget", budget, "--tool-warn", warn]
    if (budget, warn) != ("100", "10"):
        # the prompt states 100 and 10: the runner refuses other values
        # unless told they are meant (a test or a check, not the rerun)
        out.append("--budget-override")
    return out


def parse_result(stdout):
    """The runner's summary: the last JSON object in its stdout."""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return None


def _key_matcher(home):
    """A function finding the key in a text, from the runner's salted hash in
    the run's home, or None without one."""
    try:
        with open(os.path.join(home, KEY_HASH)) as f:
            info = json.load(f)
        salt, digest, length = info["salt"], info["sha256"], int(info["length"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if length < 16:
        return None
    token = re.compile(r"[A-Za-z0-9_.:+/=-]{%d,}" % length)

    def find(text):
        found = set()
        for match in token.finditer(text):
            run = match.group(0)
            # every window, also of a long run (a base64 blob): about a
            # microsecond per character
            for i in range(len(run) - length + 1):
                piece = run[i:i + length]
                if hashlib.sha256((salt + piece).encode()).hexdigest() == digest:
                    found.add(piece)
        return found
    return find


def scrub(run_id, paths=(), texts=(), log=None):
    """Redact the key (found by the runner's salted hash) in `paths`, in the
    run's own opencode/ folder, and in `texts` (returned redacted); delete
    OpenCode's database and logs in the run's home. For a run whose runner
    did not get to its own redaction (killed with its container). Returns
    (redacted texts, paths that held the key)."""
    home = run_home(run_id)
    find = _key_matcher(home)
    hits = []
    data = os.path.join(home, ".local", "share", "opencode")
    for path in glob.glob(os.path.join(data, "opencode.db*")) + glob.glob(
            os.path.join(data, "log", "*")):
        try:
            os.remove(path)
        except OSError:
            pass
    if find is None:
        if log:
            log(f"no key hash in the run home of {run_id}: its transcripts were not "
                "scanned for the key (the runner did not start?)")
        return list(texts), hits
    for path in [*paths, *transcripts(run_id)[1]]:
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", "replace")
        except OSError:
            continue
        keys = find(text)
        if keys:
            for key in keys:
                text = text.replace(key, "[redacted]")
            with open(path, "w") as f:
                f.write(text)
            hits.append(str(path))
    out = []
    for text in texts:
        for key in find(text):
            text = text.replace(key, "[redacted]")
        out.append(text)
    return out, hits


def transcripts(run_id):
    """The run's transcript files: (folder, [paths under it])."""
    source = os.path.join(run_home(run_id), OPENCODE_OUT)
    return source, sorted(p for p in glob.glob(os.path.join(source, "*"))
                          if os.path.isfile(p))
