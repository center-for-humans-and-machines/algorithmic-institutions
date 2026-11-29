"""Run a policy-finder campaign: fresh lineages, then generations iterating the best.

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
    scheduling: generations # generations: each generation starts when the
                            #   last one has finished (the ranking needs
                            #   them all); lineages (only without pruning,
                            #   top_k >= n_fresh): each lineage starts its
                            #   next version when its own last one finished
    stop_when_finished: null  # scheduling lineages only: once this share of
                            #   the lineages has finished every generation,
                            #   the others stop (the tail rule): no new
                            #   version starts, a version still before or in
                            #   its agent step is cut (stopped_tail), one past
                            #   it runs to its end; the campaign is finished
    error_retries: 3        # resumes of a version whose pipeline hit an error
    retry_wait: 600         # seconds before such a resume
    summarize: null         # a shell command run after each generation
                            #   (non-fatal; its output goes to the log)
    mode: free              # single_idea: generation 1 is the seed rule of
                            #   seeds/ in every lineage (no agent), and each
                            #   later version changes one idea of its
                            #   lineage's best version (new_instance.sh)
    openrouter_max_usage: null  # harness opencode on OpenRouter: the key's
                            #   total usage (USD) at which agents no longer
                            #   start and the campaign stops (else
                            #   PF_OPENROUTER_MAX_USAGE)
    harness: claude         # opencode: OpenCode on an OpenRouter model
    model: null             #   (harness opencode: an OpenRouter id), routed
    providers: null         #   to these upstream providers if given, in
                            #   order, no fallback (agent_runner.py)
    base_url: null          # harness opencode on a server of our own instead
                            #   of OpenRouter (model: its served name); on
                            #   DAIS "{env:PF_LLM_BASE_URL}", which the job
                            #   sets (infra/dais/campaign.slurm.sh)

The lineage best is the highest GP-peak final (`score.pool`) of any of the
lineage's scored versions. Each later generation iterates the top_k lineages
by lineage best, chosen when the generation starts. A version whose pipeline
failed (its check, its sweep, ...) counts as no improvement; its slot is not
given to another lineage. The driver reads every score, but an agent gets
nothing from it: new_instance.sh and pipeline.py give the agent its own
lineage only.

Without pruning, generation g is every lineage at version g under either
scheduling, so both run the same versions of each lineage, in the same
order, and leave the same state; `lineages` only drops the wait for the
slowest version of each generation. The scheduling is recorded in the state
(a resume under another one is refused) and printed in the log and summary.

State is `$PF_RUNS/campaign/<campaign>.json`: the members of each generation,
written before the generation runs (with `lineages`, when its first version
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
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_proxy  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULTS = {
    "n_fresh": 12, "generations": 6, "top_k": 4, "min_params": 1, "max_params": 5,
    "sobol_points": 256, "parallel": 12, "error_retries": 3, "retry_wait": 600,
    "setting": "exp2", "mode": "free", "iterate_max_params": None,
    "summarize": None, "harness": "claude", "model": None, "providers": None,
    "base_url": None, "scheduling": "generations", "stop_when_finished": None,
}
#: A version's terminal statuses: the tail rule's cut is neither a failure nor
#: an expiry
TERMINAL = ("scored", "failed", "stopped_tail")
SCHEDULINGS = ("generations", "lineages")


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
    """The harness settings: a known harness, a model for opencode, providers
    as a list of names, a cap as a number."""
    if s["harness"] not in ("claude", "opencode"):
        raise CampaignError(f"{path}: harness is claude or opencode, not {s['harness']!r}")
    if s["harness"] == "claude":
        for key in ("model", "providers"):
            if s[key] is not None:
                raise CampaignError(f"{path}: {key} is for harness opencode")
        return
    if not isinstance(s["model"], str) or not s["model"].strip():
        raise CampaignError(f"{path}: harness opencode needs model (an OpenRouter id)")
    providers = s["providers"]
    if providers is not None and (
            not isinstance(providers, list)
            or not all(isinstance(p, str) and p and "," not in p for p in providers)):
        raise CampaignError(f"{path}: providers is a list of provider names, "
                            f"not {providers!r}")
    cap = s.get("openrouter_max_usage")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float))):
        raise CampaignError(f"{path}: openrouter_max_usage is a number (USD)")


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
        if not PREFIX.fullmatch(str(self.settings["prefix"])):
            raise CampaignError(f"{path}: prefix {self.settings['prefix']!r} is not"
                                " [a-z0-9][a-z0-9_-]*")
        check_harness(self.settings, path)
        s = self.settings
        if s["scheduling"] not in SCHEDULINGS:
            raise CampaignError(f"{path}: scheduling is one of {SCHEDULINGS}, "
                                f"not {s['scheduling']!r}")
        if s["scheduling"] == "lineages" and s["top_k"] < s["n_fresh"]:
            raise CampaignError(f"{path}: scheduling lineages needs no pruning "
                                f"(top_k {s['top_k']} < n_fresh {s['n_fresh']})")
        share = s["stop_when_finished"]
        if share is not None and (
                s["scheduling"] != "lineages" or isinstance(share, bool)
                or not isinstance(share, (int, float)) or not 0 < share <= 1):
            raise CampaignError(f"{path}: stop_when_finished is a share in (0, 1] and "
                                "needs scheduling lineages")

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
        written (scheduling lineages reads the instance file and the state of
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
        env = {"PF_RUNS": str(self.pf_runs), "PF_WORKTREE_ROOT": str(self.wt_root)}
        if self.settings.get("openrouter_max_usage") is not None:
            env["PF_OPENROUTER_MAX_USAGE"] = str(self.settings["openrouter_max_usage"])
        return env

    def execute(self, args, out):
        """Run a command; its output appended to `out`. Returns the exit code."""
        with open(out, "a") as f:
            f.write(f"\n$ {' '.join(map(str, args))}\n")
            f.flush()
            return subprocess.run([str(a) for a in args], stdout=f, stderr=subprocess.STDOUT,
                                  env={**os.environ, **self.env()}).returncode

    def start_command(self, name, version):
        """The command that starts (or resumes) `version` of lineage `name`."""
        s = self.settings
        conf = self.conf(name)
        current = conf.get("version", 1) if conf else 0
        if current == version:
            return [sys.executable, HERE / "pipeline.py", "run", name]
        if current == 0 and version == 1:
            if (self.wt_root / name).exists():
                raise CampaignError(f"{self.wt_root / name} exists without an instance file")
            command = [HERE / "new_instance.sh", name, "--min-params", s["min_params"],
                       "--max-params", s["max_params"], "--sobol-points", s["sobol_points"]]
            if s["setting"] != "exp2":
                command += ["--setting", s["setting"]]
            if s["mode"] != "free":
                command += ["--mode", s["mode"]]
            if s["harness"] != "claude":
                # the agent's harness and model (agent_runner.py); later versions keep them
                command += ["--harness", s["harness"], "--model", s["model"]]
                if s["providers"]:
                    command += ["--providers", ",".join(s["providers"])]
                if s["base_url"]:
                    command += ["--base-url", s["base_url"]]
            return command
        if current == version - 1 and current >= 1:
            command = [HERE / "new_instance.sh", "--iterate-on", name]
            previous = self.version_state(name, current) or {}
            if previous.get("status") == "failed":
                command.append("--after-failure")
            if s["iterate_max_params"] is not None:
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
            if status == "stopped" and ran:
                # the agent's budget (agent_runner.BudgetError) in this run: not
                # the version's; a later `campaign run` resumes it
                raise CampaignError(f"{stem}: stopped: {state.get('error', '')[-800:]}")
            if status == "stopped_tail":
                self.log(f"{stem}: stopped_tail (the tail rule)")
                return status
            if (not state and "tail" in self.state
                    and (self.conf(name) or {}).get("version", 0) < version):
                # queued before the tail rule fired and never started (one
                # whose start began is cut by its marker instead)
                self.log(f"{stem}: not started (the tail rule)")
                return "not_started"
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
            elif state and status in ("running", "stopped"):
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

    def check_scheduling(self):
        """The scheduling and the tail rule a state ran under (generations
        and none before they were recorded) against this run's. Without
        pruning, a campaign started under generations may resume under
        lineages (the state is the same), and the rule may be added or
        changed as long as it has not fired; lineages back to generations
        only when every lineage is at the same version. Each change is
        recorded in the state (`setting_changes`) with its time."""
        s, state = self.settings, self.state
        started = bool(state["generations"])
        changes = state.setdefault("setting_changes", [])
        when = time.strftime("%Y-%m-%d %H:%M:%S")
        recorded = state.get("scheduling") or ("generations" if started else None)
        if recorded and recorded != s["scheduling"]:
            everyone = set(self.lineages())
            if s["scheduling"] == "lineages" and any(
                    {m["name"] for m in g["members"]} != everyone
                    for g in state["generations"]):
                raise CampaignError(f"{self.path}: its state ran pruned generations: it "
                                    "cannot resume under scheduling lineages")
            if s["scheduling"] == "generations":
                versions = {(self.conf(n) or {}).get("version", 0) for n in self.lineages()}
                if len(versions) > 1:
                    raise CampaignError(f"{self.path}: its state ran with scheduling lineages"
                                        f" and the lineages are at versions {sorted(versions)}:"
                                        " it cannot resume under generations")
            changes.append({"setting": "scheduling", "from": recorded,
                            "to": s["scheduling"], "at": when})
            self.log(f"scheduling changed from {recorded} to {s['scheduling']} on this resume")
        state["scheduling"] = s["scheduling"]
        share = s["stop_when_finished"]
        if started and state.get("stop_when_finished") != share:
            if "tail" in state:
                self.log(f"stop_when_finished {share} ignored: the tail rule fired at "
                         f"{state['tail']['fired']} (stop_when_finished "
                         f"{state['tail']['stop_when_finished']}); the campaign stays ended")
                return
            changes.append({"setting": "stop_when_finished",
                            "from": state.get("stop_when_finished"), "to": share, "at": when})
            self.log(f"stop_when_finished changed from {state.get('stop_when_finished')} "
                     f"to {share} on this resume")
        state["stop_when_finished"] = share

    def run(self):
        if not self.state["generations"]:
            leftover = sorted(self.wt_root.glob(f"{self.settings['prefix']}-*.tail_cut"))
            if leftover:
                raise CampaignError(f"{self.path}: a fresh campaign over leftover tail-rule "
                                    f"markers ({', '.join(p.name for p in leftover[:3])}):"
                                    " remove them or use a new prefix")
        self.check_effort()
        self.check_scheduling()
        self.save()
        total = 1 + self.settings["generations"]
        self.log(f"{self.settings['n_fresh']} lineages, scheduling "
                 f"{self.settings['scheduling']}, {total} generations"
                 + (f", stop_when_finished {self.settings['stop_when_finished']}"
                    if self.settings["stop_when_finished"] is not None else ""))
        if self.settings["scheduling"] == "lineages":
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
        """Generation `index`'s entry under scheduling lineages: every lineage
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
        starts; the running ones finish, then the campaign stops. With
        stop_when_finished, the tail rule (tail) may end it early."""
        fired = "tail" in self.state or self.tail_due(total)
        if fired:
            self.fire_tail(total)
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
                if not fired:
                    submit(name, 1)
                    continue
                # after the rule: only a started version of an unfinished
                # lineage, to its end (past its agent step) or its cut
                version = (self.conf(name) or {}).get("version", 0)
                state = self.version_state(name, version) if version else None
                if state and state.get("status") not in TERMINAL:
                    submit(name, version)
            while futures:
                try:
                    finished = next(as_completed(list(futures), timeout=60))
                except TimeoutError:
                    if fired:
                        self.stop_cut_agents(total)  # a run that started late
                    continue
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
                if not fired and self.bookkeeping(lambda: self.tail_due(total)):
                    fired = True
                    self.fire_tail(total)
                if version < total and not errors and not fired:
                    submit(name, version + 1)
        if errors:
            raise CampaignError("; ".join(map(str, errors)))
        if fired:
            self.end_tail(total)
        self.write_summary()
        self.log("campaign done" + (" (ended by the tail rule)" if fired else ""))

    def bookkeeping(self, call):
        """A summary or the rule's count while versions run: a transient read
        error is logged, not the end of the driver (None then)."""
        try:
            return call()
        except Exception as e:  # noqa: BLE001 - retried at the next completion
            self.log(f"bookkeeping failed ({type(e).__name__}: {e}); retried later")
            return None

    # -- the tail rule (stop_when_finished) ------------------------------------

    def finished_lineages(self, total):
        """The lineages whose last version is scored or failed."""
        return [n for n in self.lineages()
                if (self.version_state(n, total) or {}).get("status") in ("scored", "failed")]

    def tail_due(self, total):
        share = self.settings["stop_when_finished"]
        return share is not None and (
            len(self.finished_lineages(total)) >= share * len(self.lineages()) - 1e-9)

    def fire_tail(self, total):
        """The rule, in an order a killed job resumes from: the state first
        (the rule fired), then each cut version's marker (its pipeline stops
        before its next agent run: pipeline.TAIL_CUT), then TERM to its
        running agent (recorded, its transcripts kept and redacted, by its
        pipeline as any stopped run). A version past its agent step runs on."""
        if "tail" not in self.state:
            finished = self.finished_lineages(total)
            self.state["tail"] = {
                "fired": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stop_when_finished": self.settings["stop_when_finished"],
                "finished_lineages": finished}
            self.save()
            self.log(f"tail rule: {len(finished)} of {len(self.lineages())} lineages "
                     f"finished (stop_when_finished {self.settings['stop_when_finished']}):"
                     " no new versions; versions before or in their agent step are cut")
        self.stop_cut_agents(total)

    def cut_versions(self, total):
        """(name, version, state) of each unfinished lineage's started version
        that has not passed its agent step."""
        finished = set(self.finished_lineages(total))
        out = []
        for name in self.lineages():
            version = (self.conf(name) or {}).get("version", 0)
            if name in finished or not version:
                continue
            state = self.version_state(name, version) or {}
            if state.get("status") in TERMINAL or "agent" in state.get("done", []):
                continue
            out.append((name, version, state))
        return out

    def stop_cut_agents(self, total):
        """Mark each version the rule cuts and stop its running agent run."""
        for name, version, state in self.cut_versions(total):
            stem = stem_of(name, version)
            marker = self.wt_root / f"{stem}.tail_cut"
            if not marker.exists():
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(f"cut by the tail rule (stop_when_finished "
                               f"{self.settings['stop_when_finished']}) at "
                               f"{self.state['tail']['fired']}\n")
                os.replace(tmp, marker)
                self.log(f"{stem}: cut by the tail rule")
            run_id = (state.get("data") or {}).get("agent_current")
            if run_id:
                self.stop_agent(stem, run_id)

    def stop_agent(self, stem, run_id):
        """TERM to an agent run's container (the Apptainer backend's; another
        backend's run goes on to its own time limit)."""
        if os.environ.get("PF_AGENT_BACKEND") != "apptainer":
            self.log(f"{stem}: agent run {run_id} not stopped (backend "
                     f"{os.environ.get('PF_AGENT_BACKEND') or 'spawner'}): it ends at its limit")
            return
        import signal

        import agent_apptainer

        run = agent_apptainer.run_dir(run_id)
        try:
            # only a container of a worker alive on this node (a resume after
            # the job died finds a stale pid, maybe another node's)
            worker = json.loads((run / "worker.json").read_text())
            if not agent_apptainer._alive(worker, run):
                return
            pid = int((run / "container.pid").read_text())
            os.killpg(pid, signal.SIGTERM)
            self.log(f"{stem}: agent run {run_id} stopped (TERM)")
        except (OSError, ValueError, KeyError):
            pass  # not started yet (retried), or already ended

    def end_tail(self, total):
        """After the rule: versions never started leave the generations
        (listed in tail.not_started), every generation is finished, and each
        lineage's completed versions and cut are recorded."""
        tail = self.state["tail"]
        not_started = []
        for g in self.state["generations"]:
            kept = []
            for m in g["members"]:
                if self.version_state(m["name"], m["version"]) is None:
                    not_started.append(stem_of(m["name"], m["version"]))
                else:
                    kept.append(m)
            g["members"] = kept
            g.setdefault("finished", time.strftime("%Y-%m-%d %H:%M:%S"))
        # a rerun of a campaign the rule ended keeps what the first end recorded
        tail["not_started"] = tail.get("not_started", []) + [
            v for v in not_started if v not in tail.get("not_started", [])]
        tail["lineages"] = {}
        for name in self.lineages():
            statuses = [(self.version_state(name, v) or {}).get("status")
                        for v in range(1, total + 1)]
            cut = [v for v, st in enumerate(statuses, 1) if st == "stopped_tail"]
            tail["lineages"][name] = {
                "completed": sum(st in ("scored", "failed") for st in statuses),
                "cut_at": cut[0] if cut else None}
        self.save()
        cut = {n: x["cut_at"] for n, x in tail["lineages"].items() if x["cut_at"]}
        self.log(f"tail rule: cut {len(cut)} lineage(s) {cut}; not started: "
                 f"{len(not_started)}")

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
                rows.append({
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
                    "agent_catalogue_usd": round(catalogue, 3),
                    "agent_tokens": tokens,
                    "times": state.get("times", {}),
                })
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
        opencode = self.settings["harness"] == "opencode"
        # Claude: the plan's API-equivalent cost; OpenCode: its own price
        # catalogue (not the endpoint's bill) and the tokens
        agent_head = (" agent: OpenCode catalogue $, tokens in / cached / out (k) |"
                      if opencode else " agent, API-equivalent $ |")
        lines = [f"# Campaign {self.path.stem}", "",
                 f"Size: {self.settings['n_fresh']} lineages x "
                 f"{1 + self.settings['generations']} generations; "
                 f"scheduling: {self.state.get('scheduling') or 'generations'}"
                 + (f", reasoning effort {self.state['reasoning_effort']}"
                    if self.state.get("reasoning_effort") else "")
                 + (f", ended by the tail rule (stop_when_finished "
                    f"{self.state['tail']['stop_when_finished']}) at "
                    f"{self.state['tail']['fired']}" if self.state.get("tail") else ""),
                 "",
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
