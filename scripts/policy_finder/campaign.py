"""Run a policy-finder campaign: fresh lineages, then later versions of them.

A campaign is a YAML file (scripts/policy_finder/campaigns/*.yml):

    prefix: pf-20261104     # lineages <prefix>-1 ... <prefix>-<n_fresh>;
                            #   prefix and model may name an environment
                            #   variable, {env:NAME} (ENV_KEYS)
    n_fresh: 12             # generation 1: fresh lineages
    generations: 6          # then this many generations of --iterate-on
    top_k: 4                # ... on the lineages with the highest lineage best
    min_params: 1           # generation 1's param bounds; later versions
    max_params: 5           #   may declare any number (new_instance.sh),
    iterate_max_params: null  # or 0 to this many, when set
    sobol_points: 256
    parallel: 12            # versions running at once (agents are capped
                            #   separately by agent_runner's slots)
    error_retries: 3        # resumes of a version whose pipeline hit an error
    retry_wait: 600         # seconds before such a resume
    summarize: null         # a shell command run after each generation
                            #   (non-fatal; its output goes to the log)
    mode: free              # single_idea: generation 1 is the seed rule of
                            #   seeds/ in every lineage (no agent), and each
                            #   later version changes one idea of its
                            #   lineage's best version (new_instance.sh);
                            #   every lineage runs all its versions (top_k
                            #   does not apply), each lineage on its own
    harness: claude         # opencode: OpenCode against a model server of
    model: null             #   our own (model: its served name, base_url:
    base_url: null          #   its URL; on DAIS "{env:PF_LLM_BASE_URL}",
                            #   which the job sets: campaign.slurm.sh)

Free mode: each later generation iterates the top_k lineages by lineage
best, chosen when the generation starts; it starts when the last generation
has finished (the ranking needs them all). The lineage best is the highest
GP-peak final (`score.pool`) of any of the lineage's scored versions. A
version whose pipeline failed (its check, its sweep, ...) counts as no
improvement; its slot is not given to another lineage. The driver reads every
score, but an agent gets nothing from it: new_instance.sh and pipeline.py
give the agent its own lineage only. With harness opencode, free mode is
zero-shot only: `generations: 0`, n_fresh independent first versions.

Single-idea mode: each lineage starts its next version when its own last one
is scored or failed (a failed version leaves the lineage on its best
version: new_instance.sh --after-failure), so the lineages never wait for
each other; generation g is every lineage at version g.

State is `$PF_RUNS/campaign/<campaign>.json`: the members of each generation,
written before the generation runs (single-idea mode: when its first version
starts). `run` resumes a killed campaign: scored and
failed versions stay as they are, a version that stopped resumes where it
stopped. Before resuming a version after an error the campaign waits until
Raven answers; an error while Raven was down is not counted. A version that
still has an error after error_retries stops the campaign (that is the
environment, not the agent): fix it and `run` again.

Usage:
    python scripts/policy_finder/campaign.py run <campaign.yml>
    python scripts/policy_finder/campaign.py summary <campaign.yml>
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_proxy  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULTS = {
    "n_fresh": 12, "generations": 6, "top_k": 4, "min_params": 1, "max_params": 5,
    "sobol_points": 256, "parallel": 12, "error_retries": 3, "retry_wait": 600,
    "setting": "exp2", "mode": "free", "iterate_max_params": None,
    "summarize": None, "harness": "claude", "model": None, "base_url": None,
}
#: A version's terminal statuses
TERMINAL = ("scored", "failed")
#: Seconds new_instance.sh may take to set a version up (git, the instance
#: file) before it is killed and the campaign stops
SETUP_TIMEOUT = int(os.environ.get("PF_SETUP_TIMEOUT", "1800"))
#: The open-weight path (harness opencode): its settings, and its parameter
#: bounds, the same for every version (new_instance.sh's defaults there)
OPEN_WEIGHT_SETTINGS = ("exp1", "exp2")
OPEN_WEIGHT_PARAMS = {"min_params": 0, "max_params": 5, "iterate_max_params": 5}


class CampaignError(Exception):
    pass


#: Settings that may name an environment variable, `{env:NAME}`, expanded when
#: the campaign is loaded: one file then serves every model, the job naming
#: the served model (PF_LLM_MODEL) and a short tag for the prefix
#: (PF_MODEL_TAG; infra/dais/campaign.slurm.sh). `base_url` is not among
#: them: OpenCode reads it from the agent's environment itself. The sizes may
#: too (a submission's PF_CHAINS and PF_CHANGES for the single-idea files),
#: with a default, `{env:NAME:-20}`; they must expand to whole numbers.
ENV_KEYS = ("prefix", "model", "n_fresh", "top_k", "generations", "parallel")
INT_KEYS = ("n_fresh", "top_k", "generations", "parallel")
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


def check_harness(s, path):
    """The harness settings: claude (the handover's, nothing else read) or
    opencode with a model and the model server's base_url."""
    if s["harness"] not in ("claude", "opencode"):
        raise CampaignError(f"{path}: harness is claude or opencode, not {s['harness']!r}")
    if s["harness"] == "claude":
        return
    if not isinstance(s["model"], str) or not s["model"].strip():
        raise CampaignError(f"{path}: harness opencode needs model (the served name)")
    if not isinstance(s["base_url"], str) or not s["base_url"].strip():
        raise CampaignError(f"{path}: harness opencode needs base_url (a model server "
                            "of our own; on DAIS \"{env:PF_LLM_BASE_URL}\")")


def stem_of(name, version):
    return name if version == 1 else f"{name}-v{version}"


class Campaign:
    def __init__(self, path, pf_runs=None):
        self.path = Path(path)
        self.settings = {**DEFAULTS, **yaml.safe_load(self.path.read_text())}
        if not self.settings.get("prefix"):
            raise CampaignError(f"{path}: no prefix")
        for key in ENV_KEYS:
            self.settings[key] = expand_env(self.settings[key], key, path)
        check_harness(self.settings, path)
        s = self.settings
        if s["harness"] != "claude":
            # the open-weight path's checks; a Claude campaign is read as at
            # the handover
            if not PREFIX.fullmatch(str(s["prefix"])):
                raise CampaignError(f"{path}: prefix {s['prefix']!r} is not"
                                    " [a-z0-9][a-z0-9_-]*")
            for key in ("scheduling", "stop_when_finished"):
                if key in s:
                    raise CampaignError(f"{path}: {key} is no longer a setting (one-change"
                                        " chains run on their own; no tail rule)")
            if s["mode"] == "free" and s["generations"] != 0:
                raise CampaignError(f"{path}: free mode with harness {s['harness']} is "
                                    "zero-shot only (generations: 0)")
            if s["setting"] not in OPEN_WEIGHT_SETTINGS:
                raise CampaignError(f"{path}: the open-weight path runs settings "
                                    f"{OPEN_WEIGHT_SETTINGS}, not {s['setting']!r}")
            # every version declares 0 to 5 parameters (new_instance.sh's
            # bounds there): a file may leave them out or state them
            given = yaml.safe_load(self.path.read_text())
            for key, bound in OPEN_WEIGHT_PARAMS.items():
                if key in given and given[key] != bound:
                    raise CampaignError(f"{path}: {key} is {bound} on the open-weight "
                                        f"path, not {given[key]!r}")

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
        old = [k for k in ("tail", "scheduling", "setting_changes") if k in self.state]
        if old:
            raise CampaignError(f"{self.state_path}: a state of the removed tail rule or "
                                f"scheduling ({', '.join(old)}); rerun under a new prefix")
        self._lock = threading.Lock()

    def check_effort(self):
        """The model server's reasoning effort (PF_REASONING_EFFORT, the DAIS
        job's) is the campaign file's `reasoning_effort` when it names one,
        and the one its state recorded at its start: a campaign never mixes
        efforts, and its state carries the one it ran at. A state that has
        generations but no recorded effort (it started before efforts were
        recorded) resumes only on a model without one. Its members must carry
        the campaign's prefix (a prefix with the model's tag: another model's
        or effort's state under the same file name is refused)."""
        effort = os.environ.get("PF_REASONING_EFFORT") or None
        wanted = self.settings.get("reasoning_effort")
        # a model without any effort (the job's PF_MODEL_EFFORTS is set and
        # empty) runs a file that requires one: the shared single-idea files
        # require high, and Qwen3-Coder-Next has none
        effortless = "PF_MODEL_EFFORTS" in os.environ and not os.environ["PF_MODEL_EFFORTS"]
        if wanted is not None and str(wanted) != str(effort) and not (
                effortless and effort is None):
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

    @staticmethod
    def rank_score(score):
        """What ranks a final: its paired gain over the setting's baseline
        when it has one (generate_sim_config.py SETTINGS `baseline`; each
        version's final plays its own games), else its score."""
        return score["gain"] if score.get("gain") is not None else score["pool"]

    def lineage_best(self, name, upto=None):
        """The highest GP-peak final of the lineage's scored versions (<= upto),
        by rank_score."""
        best = -math.inf
        conf = self.conf(name)
        last = conf.get("version", 1) if conf else 0
        for v in range(1, (upto or last) + 1):
            state = self.version_state(name, v) or {}
            score = state.get("data", {}).get("score")
            if state.get("status") == "scored" and score:
                best = max(best, self.rank_score(score))
        return best

    def select(self):
        """The top_k lineages by lineage best (ties: the lower lineage number)."""
        names = self.lineages()
        ranked = sorted(names, key=lambda n: (-self.lineage_best(n), names.index(n)))
        return ranked[: self.settings["top_k"]]

    # -- running one version -------------------------------------------------

    def env(self):
        """The pipeline's environment from the campaign file."""
        return {"PF_RUNS": str(self.pf_runs), "PF_WORKTREE_ROOT": str(self.wt_root)}

    def execute(self, args, out):
        """Run a command; its output appended to `out`. Returns the exit code.

        On the open-weight path new_instance.sh runs one at a time until its
        version's instance file is written (its git set-up: concurrent
        `worktree add` and `sparse-checkout` collide on .git/config), then
        goes on to its pipeline unlocked; a first version that a killed run
        left half made (a branch or worktree, no instance file) is removed
        first."""
        command = [str(a) for a in args]
        env = {**os.environ, **self.env()}
        with open(out, "a") as f:
            f.write(f"\n$ {' '.join(command)}\n")
            f.flush()
            if not (self.open_weight() and Path(command[0]).name == "new_instance.sh"):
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
        """A first version with no instance file never ran: its worktree and
        branch, if a killed new_instance.sh left them, are removed. A branch
        with commits of its own (another run's, under another PF_RUNS: the
        same campaign file, model and size; give a rerun its RUN_TAG) is
        never removed: the campaign stops and names it."""
        if self.conf(name):
            return
        main = HERE.parents[1]
        wt, branch = self.wt_root / name, f"policy-finder/{name}"

        def git(*args):
            return subprocess.run(["git", "-C", str(main), *args], capture_output=True,
                                  text=True)
        if git("rev-parse", "--verify", "--quiet", branch).returncode == 0:
            base = os.environ.get("PF_BASE") or "main"
            own = git("rev-list", "--count", f"{base}..{branch}")
            if own.returncode != 0 or own.stdout.strip() != "0":
                raise CampaignError(
                    f"{name}: branch {branch} exists with commits of its own"
                    f" ({own.stdout.strip() or own.stderr.strip()} beyond {base}) but no"
                    f" instance in {self.wt_root}: another run's? Give this run another"
                    " prefix (RUN_TAG), or remove the branch by hand")
        if wt.exists():
            git("worktree", "unlock", str(wt))
            removed = git("worktree", "remove", "--force", str(wt))
            log.write(removed.stdout + removed.stderr)
            if removed.returncode != 0:
                raise CampaignError(f"{name}: cannot remove the half-made worktree {wt}: "
                                    f"{removed.stderr.strip()}")
        git("worktree", "prune")
        if git("rev-parse", "--verify", "--quiet", branch).returncode == 0:
            deleted = git("branch", "-D", branch)
            if deleted.returncode != 0:
                raise CampaignError(f"{name}: cannot delete the half-made branch {branch}: "
                                    f"{deleted.stderr.strip()}")
            self.log(f"{name}: removed a half-made first version (branch, worktree)")

    def start_command(self, name, version):
        """The command that starts (or resumes) `version` of lineage `name`."""
        s = self.settings
        conf = self.conf(name)
        current = conf.get("version", 1) if conf else 0
        if current == version:
            return [sys.executable, HERE / "pipeline.py", "run", name]
        if current == 0 and version == 1:
            if (self.wt_root / name).exists() and not self.open_weight():
                raise CampaignError(f"{self.wt_root / name} exists without an instance file")
            command = [HERE / "new_instance.sh", name]
            if s["harness"] == "claude":
                command += ["--min-params", s["min_params"], "--max-params", s["max_params"]]
            command += ["--sobol-points", s["sobol_points"]]
            if s["setting"] != "exp2":
                command += ["--setting", s["setting"]]
            if s["mode"] != "free":
                command += ["--mode", s["mode"]]
            if s["harness"] != "claude":
                # the agent's harness and model (agent_runner.py); later versions keep them
                command += ["--harness", s["harness"], "--model", s["model"],
                            "--base-url", s["base_url"]]
            return command
        if current == version - 1 and current >= 1:
            command = [HERE / "new_instance.sh", "--iterate-on", name]
            previous = self.version_state(name, current) or {}
            if previous.get("status") == "failed":
                command.append("--after-failure")
            if s["iterate_max_params"] is not None and s["harness"] == "claude":
                command += ["--min-params", 0, "--max-params", s["iterate_max_params"]]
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
            if status == "stopped_tail":
                raise CampaignError(f"{stem}: stopped by the removed tail rule; rerun the "
                                    "campaign under a new prefix")
            if status in ("scored", "failed"):
                self.log(f"{stem}: {status}" + (
                    f" {state['data']['score']['pool']:.2f}"
                    + (f" (gain {state['data']['score']['gain']:+.2f})"
                       if state['data']['score'].get('gain') is not None else "")
                    if status == "scored" else
                    f" at {self._failed_step(state)}"))
                return status
            if state and status == "error":
                if ran:  # an error this run hit: give the environment time
                    time.sleep(self.settings["retry_wait"])
                if self.wait_for_cluster(stem):
                    # Raven was down: the error says nothing about the version
                    self.log(f"{stem}: error while Raven was down, resuming")
                else:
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
            # a check's slow lineages: PF_CAMPAIGN_SLOW=<lineage>=<s>[,...]
            for slow in filter(None, os.environ.get("PF_CAMPAIGN_SLOW", "").split(",")):
                if slow.partition("=")[0] == name:
                    time.sleep(float(slow.partition("=")[2]))
            code = self.execute(self.start_command(name, version), out)
            ran = True
            after = self.version_state(name, version)
            if after is None or after == state and after.get("status") != "error":
                # the command failed before the pipeline wrote anything new
                raise CampaignError(f"{stem}: start failed (exit {code}), see {out}")

    @staticmethod
    def cluster_up():
        try:
            cluster_proxy.queue()
            return True
        except Exception:  # noqa: BLE001 - any failure to reach Raven
            return False

    def wait_for_cluster(self, stem):
        """Until Raven answers squeue; True if it did not at first."""
        waited = False
        while not self.cluster_up():
            if not waited:
                self.log(f"{stem}: Raven does not answer, waiting for it")
            waited = True
            time.sleep(max(self.settings["retry_wait"], 60))
        return waited

    @staticmethod
    def _failed_step(state):
        done = state.get("done", [])
        steps = ("export", "agent", "collect", "check", "sweep_config", "sweep_snap",
                 "image_check", "sweep_jobs", "sweep_fetch", "fit", "final_config",
                 "final_snap", "final_jobs", "final_fetch")
        return next((s for s in steps if s not in done), "?")

    # -- the campaign --------------------------------------------------------

    def members(self, index):
        """Generation `index`'s members, chosen (and saved) when it starts."""
        generations = self.state["generations"]
        if index < len(generations):
            return generations[index]["members"]
        if index == 0:
            names, version = self.lineages(), {n: 1 for n in self.lineages()}
        else:
            names = self.select()
            # a lineage's newest version that no generation holds yet (run
            # ahead of its selection, from the same history) is adopted
            # rather than followed by another
            held = {(m["name"], m["version"]) for g in generations for m in g["members"]}
            version = {}
            for n in names:
                current = self.conf(n)["version"]
                version[n] = current if (n, current) not in held else current + 1
            self.log(f"generation {index + 1}: lineage bests "
                     + ", ".join(f"{n} {self.lineage_best(n):.2f}" for n in names))
        members = [{"name": n, "version": version[n]} for n in names]
        generations.append({"index": index + 1, "members": members,
                            "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.save()
        return members

    def open_weight(self):
        """Harness opencode: the open-weight path. A Claude campaign keeps the
        handover's state, log and summary (commit 324293f1): no effort or
        size in its state, no size line."""
        return self.settings["harness"] != "claude"

    def run(self):
        total = 1 + self.settings["generations"]
        if self.open_weight():
            self.check_effort()
            self.save()
            self.log(f"{self.settings['n_fresh']} lineages, {total} generations, "
                     f"mode {self.settings['mode']}")
        if self.settings["mode"] == "single_idea":
            return self.run_lineages(total)
        for index in range(total):
            members = self.members(index)
            self.log(f"generation {index + 1}/{total}: "
                     + ", ".join(stem_of(m["name"], m["version"]) for m in members))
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
            self.state["generations"][index]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save()
            self.summarize()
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
                    self.bookkeeping(self.summarize)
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

    def summarize(self):
        command = self.settings.get("summarize")
        if not command:
            return
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        self.log(f"summarize exited {result.returncode}: {result.stdout[-500:]}"
                 f"{result.stderr[-500:]}")

    # -- the summary ---------------------------------------------------------

    def rows(self):
        rows = []
        for generation in self.state["generations"]:
            for m in generation["members"]:
                state = self.version_state(m["name"], m["version"]) or {}
                data = state.get("data", {})
                score = data.get("score") or {}
                runs = data.get("agent_runs", [])
                cost = sum((r.get("result") or {}).get("total_cost_usd") or 0 for r in runs)
                # harness opencode: OpenCode's catalogue cost and the tokens
                catalogue = sum((r.get("result") or {}).get("cost_catalog_usd") or 0
                                for r in runs)
                tokens = {k: sum(((r.get("result") or {}).get("tokens") or {}).get(k) or 0
                                 for r in runs)
                          for k in ("input", "cache_read", "output")}
                row = {
                    "generation": generation["index"], "name": m["name"],
                    "version": m["version"], "stem": stem_of(m["name"], m["version"]),
                    "status": state.get("status", "pending"),
                    "failed_step": (self._failed_step(state)
                                    if state.get("status") == "failed" else None),
                    "pool": score.get("pool"), "pool_se": score.get("pool_se"),
                    "gain": score.get("gain"), "gain_se": score.get("gain_se"),
                    "best_of_n": score.get("best_of_n"),
                    "best_of_n_se": score.get("best_of_n_se"),
                    "n_points": score.get("n_points"),
                    "pools": score.get("pools"),
                    "agent_cost_usd": round(cost, 2),
                    "times": state.get("times", {}),
                }
                if self.open_weight():
                    row.update(agent_catalogue_usd=round(catalogue, 3), agent_tokens=tokens,
                               attempts=len(runs))
                rows.append(row)
        return rows

    def write_summary(self):
        rows = self.rows()
        (self.dir / f"{self.path.stem}.rows.json").write_text(json.dumps(rows, indent=2) + "\n")

        def num(x, se=None):
            if x is None:
                return ""
            return f"{x:.2f}" + (f" ± {se:.2f}" if se is not None else "")

        # against each opponent, when the setting has several (exp2_multi)
        rivals = sorted({k for r in rows for k in (r.get("pools") or {})})
        extra = "".join(f" {k} |" for k in rivals)
        gains = any(r.get("gain") is not None for r in rows)
        extra = (" gain over baseline |" if gains else "") + extra
        opencode = self.open_weight()
        # Claude: the plan's API-equivalent cost; OpenCode: its own price
        # catalogue (not the endpoint's bill) and the tokens
        agent_head = (" agent: OpenCode catalogue $, tokens in / cached / out (k) |"
                      if opencode else " agent, API-equivalent $ |")
        size = ([f"Size: {self.settings['n_fresh']} lineages x "
                 f"{1 + self.settings['generations']} generations; "
                 f"mode {self.settings['mode']}"
                 + (f", reasoning effort {self.state['reasoning_effort']}"
                    if self.state.get("reasoning_effort") else "")
                 + (f", tool budget {self.state['tool_budget']}"
                    if self.state.get("tool_budget") is not None else ""), ""]
                if opencode else [])
        lines = [f"# Campaign {self.path.stem}", "", *size,
                 f"| gen | version | status | GP peak | best of n |{extra}{agent_head}",
                 "|---|---|---|---|---|" + "---|" * (len(rivals) + gains) + "---|"]
        for r in rows:
            status = r["status"] + (f" ({r['failed_step']})" if r["failed_step"] else "")
            pools = r.get("pools") or {}
            cells = "".join(
                f" {num(pools[k]['pool'], pools[k]['pool_se']) if k in pools else ''} |"
                for k in rivals
            )
            if gains:
                cells = f" {num(r.get('gain'), r.get('gain_se'))} |" + cells
            if opencode:
                t = r.get("agent_tokens") or {}
                agent = (f"{r.get('agent_catalogue_usd', 0)}, "
                         + " / ".join(f"{(t.get(k) or 0) / 1000:.0f}"
                                      for k in ("input", "cache_read", "output")))
            else:
                agent = r["agent_cost_usd"]
            lines.append(f"| {r['generation']} | {r['stem']} | {status} "
                         f"| {num(r['pool'], r['pool_se'])} "
                         f"| {num(r['best_of_n'], r['best_of_n_se'])} |{cells}"
                         f" {agent} |")
        if opencode:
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
