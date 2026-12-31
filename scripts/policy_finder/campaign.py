"""Run a policy-finder campaign: lineages of instance versions.

A campaign is a YAML file (scripts/policy_finder/campaigns/*.yml):

    prefix: pfzs-exp2-x     # lineages <prefix>-1 ... <prefix>-<n_fresh>;
                            #   prefix and model may name an environment
                            #   variable, {env:NAME} (ENV_KEYS)
    n_fresh: 12             # lineages
    generations: 0          # versions after the first in each lineage
    mode: free              # free: zero-shot, one first version per lineage
                            #   (generations: 0); single_idea: version 1 is
                            #   the seed rule of seeds/ in every lineage (no
                            #   agent), and each later version changes one
                            #   idea of its lineage's best version
                            #   (new_instance.sh)
    setting: exp2           # exp2 or exp1
    sobol_points: 256
    parallel: 12            # versions running at once (agents are capped
                            #   separately by agent_runner's slots)
    error_retries: 3        # resumes of a version whose pipeline hit an error
    retry_wait: 600         # seconds before such a resume
    reasoning_effort: high  # optional: the effort the model server must run at
    model: null             # the served model's name
    base_url: null          # the model server's URL; on DAIS
                            #   "{env:PF_LLM_BASE_URL}", which the job sets
                            #   (campaign.slurm.sh)

`harness: opencode` may be stated (the only agent there is). Every version
declares 0 to 5 parameters; `min_params`, `max_params` and
`iterate_max_params` may be stated with those values only.

Each lineage starts its next version when its own last one is scored or
failed (a failed version leaves the lineage on its best version:
new_instance.sh --after-failure), so the lineages never wait for each other;
generation g is every lineage at version g. The driver reads every score,
but an agent gets nothing from it: new_instance.sh and pipeline.py give the
agent its own lineage only.

State is `$PF_RUNS/campaign/<campaign>.json`: the members of each
generation, written when its first version starts. The run folder
(run_store.py) is made when the campaign starts, its settings go into the
run's manifest, and at the end every version's folder is completed and, with
PF_S3_URI set, the run is uploaded (run_store.sync). `run` resumes a killed
campaign: scored and failed versions stay as they are, a version that
stopped resumes where it stopped. A version that still has an error after
error_retries stops the campaign (that is the environment, not the agent):
fix it and `run` again.

Usage:
    python scripts/policy_finder/campaign.py run <campaign.yml>
    python scripts/policy_finder/campaign.py summary <campaign.yml>
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_store  # noqa: E402

DEFAULTS = {
    "n_fresh": 12, "generations": 6, "sobol_points": 256, "parallel": 12,
    "error_retries": 3, "retry_wait": 600, "setting": "exp2", "mode": "free",
    "harness": "opencode", "model": None, "base_url": None,
}
#: A version's terminal statuses
TERMINAL = ("scored", "failed")
#: Seconds new_instance.sh may take to set a version up (the working folder,
#: the instance file) before it is killed and the campaign stops
SETUP_TIMEOUT = int(os.environ.get("PF_SETUP_TIMEOUT", "1800"))
#: The settings and modes there are prompts for, and the parameter bounds,
#: the same for every version (instance_settings.PARAMS)
SETTINGS = ("exp1", "exp2")
MODES = ("free", "single_idea")
PARAMS = {"min_params": 0, "max_params": 5, "iterate_max_params": 5}
#: Keys that are no longer settings
REMOVED = ("top_k", "summarize", "scheduling", "stop_when_finished")


class CampaignError(Exception):
    pass


#: Settings that may name an environment variable, `{env:NAME}`, expanded when
#: the campaign is loaded: one file then serves every model, the job naming
#: the served model (PF_LLM_MODEL) and a short tag for the prefix
#: (PF_MODEL_TAG; infra/dais/campaign.slurm.sh). `base_url` is not among
#: them: OpenCode reads it from the agent's environment itself. The sizes may
#: too (a submission's PF_CHAINS and PF_CHANGES for the single-idea files),
#: with a default, `{env:NAME:-20}`; they must expand to whole numbers.
ENV_KEYS = ("prefix", "model", "n_fresh", "generations", "parallel")
INT_KEYS = ("n_fresh", "generations", "parallel")
ENV_REF = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
#: A prefix as new_instance.sh accepts instance names
PREFIX = re.compile(r"[a-z0-9][a-z0-9_-]*")


def expand_env(value, key, path):
    """`value` with every `{env:NAME}` replaced by that variable's value."""
    if not isinstance(value, str):
        return value

    def sub(match):
        found = os.environ.get(match.group(1))
        if not found and match.group(2) is not None:
            return match.group(2)  # the default, `{env:NAME:-default}`
        if not found:
            raise CampaignError(f"{path}: {key} names {match.group(1)}, which is not set")
        return found
    out = ENV_REF.sub(sub, value)
    if key in INT_KEYS:
        if not out.isdigit() or int(out) < 1:
            raise CampaignError(f"{path}: {key} is {out!r}, not a whole number >= 1")
        return int(out)
    return out


def check_settings(s, given, path):
    """The campaign's settings: a model and the model server's base_url, a
    known setting and mode, zero-shot without later generations, the fixed
    parameter bounds, no removed key."""
    if s["harness"] != "opencode":
        raise CampaignError(f"{path}: harness is opencode (the only agent), not "
                            f"{s['harness']!r}")
    if not isinstance(s["model"], str) or not s["model"].strip():
        raise CampaignError(f"{path}: needs model (the served name)")
    if not isinstance(s["base_url"], str) or not s["base_url"].strip():
        raise CampaignError(f"{path}: needs base_url (a model server of our own; on "
                            "DAIS \"{env:PF_LLM_BASE_URL}\")")
    if not PREFIX.fullmatch(str(s["prefix"])):
        raise CampaignError(f"{path}: prefix {s['prefix']!r} is not [a-z0-9][a-z0-9_-]*")
    for key in REMOVED:
        if key in given:
            raise CampaignError(f"{path}: {key} is no longer a setting")
    if s["mode"] not in MODES:
        raise CampaignError(f"{path}: mode is {' or '.join(MODES)}, not {s['mode']!r}")
    if s["mode"] == "free" and s["generations"] != 0:
        raise CampaignError(f"{path}: free mode is zero-shot only (generations: 0)")
    if s["setting"] not in SETTINGS:
        raise CampaignError(f"{path}: there are prompts for settings {SETTINGS}, not "
                            f"{s['setting']!r}")
    # every version declares 0 to 5 parameters (instance_settings.PARAMS): a
    # file may leave them out or state them
    for key, bound in PARAMS.items():
        if key in given and given[key] != bound:
            raise CampaignError(f"{path}: {key} is {bound}, not {given[key]!r}")


def stem_of(name, version):
    return name if version == 1 else f"{name}-v{version}"


class Campaign:
    def __init__(self, path, pf_runs=None):
        self.path = Path(path)
        given = yaml.safe_load(self.path.read_text())
        self.settings = {**DEFAULTS, **given}
        if not self.settings.get("prefix"):
            raise CampaignError(f"{path}: no prefix")
        for key in ENV_KEYS:
            self.settings[key] = expand_env(self.settings[key], key, path)
        check_settings(self.settings, given, path)

        self.pf_runs = Path(pf_runs or os.environ.get("PF_RUNS") or "")
        if not str(self.pf_runs) or str(self.pf_runs) == ".":
            raise CampaignError("set PF_RUNS")
        self.wt_root = Path(os.environ.get("PF_WORKTREE_ROOT") or self.pf_runs / "worktrees")
        self.dir = self.pf_runs / "campaign"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / f"{self.path.stem}.json"
        self.log_path = self.dir / f"{self.path.stem}.log"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                      else {"generations": []})
        self._lock = threading.Lock()

    def check_effort(self):
        """The model server's reasoning effort (PF_REASONING_EFFORT, the DAIS
        job's) is the campaign file's `reasoning_effort` when it names one,
        and the one its state recorded at its start: a campaign never mixes
        efforts, and its state carries the one it ran at. A state that has
        generations but no recorded effort (it started before efforts were
        recorded) resumes only without an effort. Its members must carry
        the campaign's prefix (a prefix with the model's tag: another model's
        or effort's state under the same file name is refused)."""
        effort = os.environ.get("PF_REASONING_EFFORT") or None
        wanted = self.settings.get("reasoning_effort")
        if wanted is not None and str(wanted) != str(effort):
            raise CampaignError(f"{self.path}: reasoning_effort {wanted}, but the server's "
                                f"is {effort} (REASONING_EFFORT of the job)")
        prefix = f"{self.settings['prefix']}-"
        others = sorted({m["name"] for g in self.state["generations"] for m in g["members"]
                         if not m["name"].startswith(prefix)})
        if others:
            raise CampaignError(f"{self.path}: its state holds lineages of another prefix "
                                f"than {self.settings['prefix']}: {', '.join(others[:3])}")
        # the campaign's size (chains, changes): a submission's, never changed
        # once it started
        size = {"lineages": self.settings["n_fresh"],
                "generations": self.settings["generations"]}
        # (a state from before sizes were recorded is stamped: another size
        # than its own has another prefix, which the check above refuses)
        if self.state["generations"] and self.state.get("size"):
            recorded = self.state["size"]
            if recorded != size:
                raise CampaignError(f"{self.path}: its state ran with {recorded['lineages']}"
                                    f" lineages and {recorded['generations']} generations "
                                    f"after the first; this run asks for {size['lineages']}"
                                    f" and {size['generations']}")
        self.state["size"] = size
        # the agents' tool budget (PF_TOOL_BUDGET, agent_runner.runner_options;
        # 100 when unset), as the effort: one per campaign
        budget = int(os.environ.get("PF_TOOL_BUDGET", "").strip() or 100)
        warn = int(os.environ.get("PF_TOOL_WARN", "").strip() or 10)
        for key, value in (("tool_budget", budget), ("tool_warn", warn)):
            if self.state.get(key, value) != value:
                raise CampaignError(f"{self.path}: its state ran with {key} "
                                    f"{self.state[key]}; this run's is {value}")
            self.state[key] = value
        if "reasoning_effort" not in self.state:
            if self.state["generations"] and effort is not None:
                raise CampaignError(f"{self.path}: its state started without a recorded "
                                    f"reasoning effort; the server's is {effort}")
            self.state["reasoning_effort"] = effort
        elif self.state["reasoning_effort"] != effort:
            raise CampaignError(f"{self.path}: its state ran at reasoning effort "
                                f"{self.state['reasoning_effort']}, the server's is {effort}")

    # -- bookkeeping ---------------------------------------------------------

    def save(self):
        with self._lock:
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=2) + "\n")
            os.replace(tmp, self.state_path)

    def log(self, message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        with self._lock:
            print(line, flush=True)
            with open(self.log_path, "a") as f:
                f.write(line + "\n")

    def lineages(self):
        prefix = self.settings["prefix"]
        return [f"{prefix}-{i}" for i in range(1, self.settings["n_fresh"] + 1)]

    @staticmethod
    def read_json(path, tries=20):
        """A JSON file, or None when there is none; a file caught while being
        written (single-idea mode reads the instance file and the state of
        versions that run meanwhile) is read again."""
        for attempt in range(tries):
            if not path.exists():
                return None
            try:
                return json.loads(path.read_text())
            except ValueError:
                if attempt == tries - 1:
                    raise
                threading.Event().wait(0.1)

    def conf(self, name):
        return self.read_json(self.wt_root / name / ".claude/policy_finder.json")

    def version_state(self, name, version):
        return self.read_json(self.wt_root / f"{stem_of(name, version)}.state.json")

    def lineage_best(self, name, upto=None):
        """The highest GP-peak final of the lineage's scored versions (<= upto)."""
        best = -math.inf
        conf = self.conf(name)
        last = conf.get("version", 1) if conf else 0
        for v in range(1, (upto or last) + 1):
            state = self.version_state(name, v) or {}
            score = state.get("data", {}).get("score")
            if state.get("status") == "scored" and score:
                best = max(best, score["pool"])
        return best

    # -- running one version -------------------------------------------------

    def env(self):
        """The pipeline's environment from the campaign file."""
        return {"PF_RUNS": str(self.pf_runs), "PF_WORKTREE_ROOT": str(self.wt_root)}

    def execute(self, args, out):
        """Run a command; its output appended to `out`. Returns the exit code.

        new_instance.sh runs one at a time until its version's instance file
        is written (its set-up: the run folder's code on the first, a copy of
        it into the working folder), then goes on to its pipeline unlocked; a
        first version that a killed run left half made (a working folder, no
        instance file) is removed first."""
        command = [str(a) for a in args]
        env = {**os.environ, **self.env()}
        with open(out, "a") as f:
            f.write(f"\n$ {' '.join(command)}\n")
            f.flush()
            if Path(command[0]).name != "new_instance.sh":
                return subprocess.run(command, stdout=f, stderr=subprocess.STDOUT,
                                      env=env).returncode
            iterate = "--iterate-on" in command
            name = command[command.index("--iterate-on") + 1] if iterate else command[1]
            with self.instance_lock():
                if not iterate:
                    self.discard_half_made(name, f)
                target = (self.conf(name) or {}).get("version", 0) + 1
                proc = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env)
                started, said = time.time(), 0
                while proc.poll() is None and (
                        (self.conf(name) or {}).get("version", 0) < target):
                    waited = time.time() - started
                    if waited > SETUP_TIMEOUT:
                        proc.kill()
                        proc.wait()
                        raise CampaignError(f"{name}: new_instance.sh did not write version"
                                            f" {target}'s instance file in {SETUP_TIMEOUT} s"
                                            f" (killed; see {out})")
                    if waited > said + 300:
                        said += 300
                        self.log(f"{name}: new_instance.sh still setting up version "
                                 f"{target} after {said} s (the others wait)")
                    threading.Event().wait(0.2)
            return proc.wait()

    def instance_lock(self):
        """One instance set-up at a time across the job's campaign drivers:
        flock on a node-local file (PF_LOCKS, as the pipeline's locks; flock
        does not exclude reliably on GPFS), else beside the states."""
        import contextlib
        import fcntl

        folder = Path(os.environ.get("PF_LOCKS") or self.dir)
        folder.mkdir(parents=True, exist_ok=True)

        @contextlib.contextmanager
        def held():
            with open(folder / ".new_instance.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
        return held()

    def discard_half_made(self, name, log):
        """A first version with no instance file never ran: its working
        folder, if a killed new_instance.sh left one, is removed. A chain
        that recorded versions in this run is never removed: the campaign
        stops and names it."""
        if self.conf(name):
            return
        wt = self.wt_root / name
        versions = self.pf_runs / "chains" / name / "versions"
        if versions.is_dir() and any(versions.iterdir()):
            raise CampaignError(
                f"{name}: {versions} holds recorded versions but {wt} has no instance"
                " file: rebuild the working folder (run_store.new_chain) or give this"
                " run another prefix (RUN_TAG)")
        if os.path.lexists(wt):
            shutil.rmtree(wt)
            log.write(f"removed the half-made working folder {wt}\n")
            self.log(f"{name}: removed a half-made first version (its working folder)")

    def start_command(self, name, version):
        """The command that starts (or resumes) `version` of lineage `name`."""
        s = self.settings
        conf = self.conf(name)
        current = conf.get("version", 1) if conf else 0
        if current == version:
            return [sys.executable, HERE / "pipeline.py", "run", name]
        if current == 0 and version == 1:
            command = [HERE / "new_instance.sh", name, "--sobol-points", s["sobol_points"]]
            if s["setting"] != "exp2":
                command += ["--setting", s["setting"]]
            if s["mode"] != "free":
                command += ["--mode", s["mode"]]
            # the agent's model; later versions keep it
            command += ["--model", s["model"], "--base-url", s["base_url"]]
            return command
        if current == version - 1 and current >= 1:
            command = [HERE / "new_instance.sh", "--iterate-on", name]
            previous = self.version_state(name, current) or {}
            if previous.get("status") == "failed":
                command.append("--after-failure")
            return command
        raise CampaignError(f"{name} is at version {current}, cannot run version {version}")

    def run_version(self, name, version):
        """Run one version until it is scored or failed; return its status."""
        stem = stem_of(name, version)
        out = self.wt_root / f"{stem}.campaign.out"
        self.wt_root.mkdir(parents=True, exist_ok=True)
        retries, ran = 0, False
        while True:
            state = self.version_state(name, version) or {}
            status = state.get("status")
            if status in ("scored", "failed"):
                self.log(f"{stem}: {status}" + (
                    f" {state['data']['score']['pool']:.2f}" if status == "scored" else
                    f" at {self._failed_step(state)}"))
                return status
            if state and status == "error":
                if ran:  # an error this run hit: give the environment time
                    time.sleep(self.settings["retry_wait"])
                if retries >= self.settings["error_retries"]:
                    raise CampaignError(f"{stem}: error after {retries} retries: "
                                        f"{state.get('error', '')[-800:]}")
                retries += 1
                self.log(f"{stem}: error, resuming "
                         f"({retries}/{self.settings['error_retries']})")
            elif state and status == "running":
                self.log(f"{stem}: resuming")
            else:
                self.log(f"{stem}: starting")
            code = self.execute(self.start_command(name, version), out)
            ran = True
            after = self.version_state(name, version)
            if after is None or after == state and after.get("status") != "error":
                # the command failed before the pipeline wrote anything new
                raise CampaignError(f"{stem}: start failed (exit {code}), see {out}")

    @staticmethod
    def _failed_step(state):
        done = state.get("done", [])
        steps = ("export", "agent", "collect", "check", "sweep_config", "sweep_snap",
                 "image_check", "sweep_jobs", "sweep_fetch", "fit", "final_config",
                 "final_snap", "final_jobs", "final_fetch")
        return next((s for s in steps if s not in done), "?")

    # -- the campaign --------------------------------------------------------

    def members(self):
        """The first generation's members (zero-shot: the only one), saved
        when it starts."""
        generations = self.state["generations"]
        if generations:
            return generations[0]["members"]
        members = [{"name": n, "version": 1} for n in self.lineages()]
        generations.append({"index": 1, "members": members,
                            "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.save()
        return members

    def start_run(self):
        """The run folder (run_store.init: its code, once) and this campaign's
        settings, model and images in its manifest."""
        try:
            run_store.init(self.pf_runs, HERE.parents[1])
            run_store.annotate(self.pf_runs, "campaigns", {self.path.stem: {
                "file": str(self.path), "settings": self.settings,
                "reasoning_effort": self.state.get("reasoning_effort"),
                "tool_budget": self.state.get("tool_budget"),
                "images": {key: os.environ[key] for key in (
                    "SIM_SIF_SHA256", "AGENT_SIF_SHA256") if os.environ.get(key)}}})
        except run_store.RunStoreError as e:
            raise CampaignError(f"the run folder {self.pf_runs}: {e}") from None

    def finish_run(self):
        """Every version's folder completed (run_store.archive_version, also a
        version whose pipeline died before it could), then, with PF_S3_URI
        set, the run uploaded. Never fails the campaign."""
        for generation in self.state["generations"]:
            for m in generation["members"]:
                name, stem = m["name"], stem_of(m["name"], m["version"])
                if (self.wt_root / f"{stem}.state.json").exists():
                    self.bookkeeping(lambda: run_store.archive_version(
                        self.pf_runs, name, stem, wt=self.wt_root / name))
        if os.environ.get("PF_S3_URI"):
            run_store.sync(self.pf_runs, log=self.log)

    def run(self):
        total = 1 + self.settings["generations"]
        self.check_effort()
        self.save()
        self.start_run()
        try:
            self._run(total)
        finally:
            self.finish_run()

    def _run(self, total):
        self.log(f"{self.settings['n_fresh']} lineages, {total} generations, "
                 f"mode {self.settings['mode']}")
        if self.settings["mode"] == "single_idea":
            return self.run_lineages(total)
        members = self.members()
        self.log("generation 1/1: " + ", ".join(stem_of(m["name"], m["version"])
                                                for m in members))
        with ThreadPoolExecutor(self.settings["parallel"]) as pool:
            futures = [pool.submit(self.run_version, m["name"], m["version"])
                       for m in members]
            errors = []
            for future in futures:
                try:
                    future.result()
                except Exception as e:  # noqa: BLE001 - all members finish first
                    errors.append(e)
        self.write_summary()
        if errors:
            raise CampaignError("; ".join(map(str, errors)))
        self.state["generations"][0]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.save()
        self.log("campaign done")

    def generation(self, index):
        """Generation `index`'s entry in single-idea mode: every lineage
        at version index + 1, written when its first version starts."""
        generations = self.state["generations"]
        new = len(generations) <= index
        while len(generations) <= index:
            g = len(generations)
            generations.append({
                "index": g + 1,
                "members": [{"name": n, "version": g + 1} for n in self.lineages()],
                "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        if new:
            self.save()
            self.log(f"generation {index + 1}/{1 + self.settings['generations']} started")
        return generations[index]

    def run_lineages(self, total):
        """Each lineage's versions 1..total in order, the next one submitted
        as soon as its own previous one is scored or failed; at most
        `parallel` at once, first come first served (so breadth-first when
        there are fewer workers than lineages). A version's error stops new
        starts; the running ones finish, then the campaign stops."""
        done = {(m["name"], m["version"])
                for g in self.state["generations"] for m in g["members"]
                if (self.version_state(m["name"], m["version"]) or {}).get("status")
                in TERMINAL}
        errors, futures = [], {}
        with ThreadPoolExecutor(self.settings["parallel"]) as pool:

            def submit(name, version):
                self.generation(version - 1)
                future = pool.submit(self.run_version, name, version)
                futures[future] = (name, version)

            for name in self.lineages():
                submit(name, 1)
            while futures:
                finished = next(as_completed(list(futures)))
                name, version = futures.pop(finished)
                try:
                    finished.result()
                    done.add((name, version))
                except Exception as e:  # noqa: BLE001 - the others finish first
                    errors.append(e)
                g = self.state["generations"][version - 1]
                if not g.get("finished") and all(
                        (m["name"], m["version"]) in done for m in g["members"]):
                    g["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    self.save()
                    self.log(f"generation {version}/{total} finished")
                self.bookkeeping(self.write_summary)
                if version < total and not errors:
                    submit(name, version + 1)
        if errors:
            raise CampaignError("; ".join(map(str, errors)))
        self.write_summary()
        self.log("campaign done")

    def bookkeeping(self, call):
        """A summary while versions run: a transient read
        error is logged, not the end of the driver (None then)."""
        try:
            return call()
        except Exception as e:  # noqa: BLE001 - retried at the next completion
            self.log(f"bookkeeping failed ({type(e).__name__}: {e}); retried later")
            return None

    # -- the summary ---------------------------------------------------------

    def rows(self):
        rows = []
        for generation in self.state["generations"]:
            for m in generation["members"]:
                state = self.version_state(m["name"], m["version"]) or {}
                data = state.get("data", {})
                score = data.get("score") or {}
                runs = data.get("agent_runs", [])
                # OpenCode's catalogue cost and the tokens
                catalogue = sum((r.get("result") or {}).get("cost_catalog_usd") or 0
                                for r in runs)
                tokens = {k: sum(((r.get("result") or {}).get("tokens") or {}).get(k) or 0
                                 for r in runs)
                          for k in ("input", "cache_read", "output")}
                rows.append({
                    "generation": generation["index"], "name": m["name"],
                    "version": m["version"], "stem": stem_of(m["name"], m["version"]),
                    "status": state.get("status", "pending"),
                    "failed_step": (self._failed_step(state)
                                    if state.get("status") == "failed" else None),
                    "pool": score.get("pool"), "pool_se": score.get("pool_se"),
                    "best_of_n": score.get("best_of_n"),
                    "best_of_n_se": score.get("best_of_n_se"),
                    "n_points": score.get("n_points"),
                    "times": state.get("times", {}),
                    "agent_catalogue_usd": round(catalogue, 3), "agent_tokens": tokens,
                    "attempts": len(runs),
                })
        return rows

    def write_summary(self):
        rows = self.rows()
        (self.dir / f"{self.path.stem}.rows.json").write_text(json.dumps(rows, indent=2) + "\n")

        def num(x, se=None):
            if x is None:
                return ""
            return f"{x:.2f}" + (f" ± {se:.2f}" if se is not None else "")

        # OpenCode's own price catalogue (not the endpoint's bill) and the tokens
        size = (f"Size: {self.settings['n_fresh']} lineages x "
                f"{1 + self.settings['generations']} generations; "
                f"mode {self.settings['mode']}"
                + (f", reasoning effort {self.state['reasoning_effort']}"
                   if self.state.get("reasoning_effort") else "")
                + (f", tool budget {self.state['tool_budget']}"
                   if self.state.get("tool_budget") is not None else ""))
        lines = [f"# Campaign {self.path.stem}", "", size, "",
                 "| gen | version | status | GP peak | best of n |"
                 " agent: OpenCode catalogue $, tokens in / cached / out (k) |",
                 "|---|---|---|---|---|---|"]
        for r in rows:
            status = r["status"] + (f" ({r['failed_step']})" if r["failed_step"] else "")
            t = r.get("agent_tokens") or {}
            agent = (f"{r.get('agent_catalogue_usd', 0)}, "
                     + " / ".join(f"{(t.get(k) or 0) / 1000:.0f}"
                                  for k in ("input", "cache_read", "output")))
            lines.append(f"| {r['generation']} | {r['stem']} | {status} "
                         f"| {num(r['pool'], r['pool_se'])} "
                         f"| {num(r['best_of_n'], r['best_of_n_se'])} | {agent} |")
        agents = [r for r in rows if r.get("attempts")]
        more = sum(r["attempts"] > 1 for r in agents)
        lines += ["", f"Versions that needed more than one attempt: {more} of "
                  f"{len(agents)} with an agent."]
        lines += ["", "| lineage | best GP peak |", "|---|---|"]
        for n in sorted(self.lineages(), key=lambda n: -self.lineage_best(n)):
            best = self.lineage_best(n)
            lines.append(f"| {n} | {'' if best == -math.inf else f'{best:.2f}'} |")
        text = "\n".join(lines) + "\n"
        (self.dir / f"{self.path.stem}.summary.md").write_text(text)
        return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("campaign")
    args = ap.parse_args()
    try:
        campaign = Campaign(args.campaign)
        if args.cmd == "summary":
            print(campaign.write_summary(), end="")
            return
        campaign.run()
    except CampaignError as e:
        sys.exit(f"FAIL: {e}")


if __name__ == "__main__":
    main()
