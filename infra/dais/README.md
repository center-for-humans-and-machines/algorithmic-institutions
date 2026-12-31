# DAIS scripts

These scripts run the open-weight policy finder on the DAIS cluster. One GPU job serves a model with vLLM, runs OpenCode agents against it, and runs the sims on the job's CPUs. Nothing outside the cluster is used. `common.sh` holds the shared settings. The measurements behind the settings are in `docs/reports/dais_open_weight_setup.md`.

Three models are supported, one profile each in `model_profiles/`:

| Profile (`MODEL_PROFILE`) | Model | vLLM image | Served context | Default effort |
|---|---|---|---|---|
| `deepseek-v4.1-flash-1017` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | v0.34.0 | 1,048,576 | `max` |
| `glm-5.3` | `zai-org/GLM-5.3` | v0.34.0 | 262,144 | `max` |
| `hy4-fp8` | `tencent/Hy4-FP8` | nightly `70b67cf8` | 294,912 | `high` |

Each one is served on one node of 8 GPUs (tensor parallel 8). The campaigns run every model at reasoning effort `high`.

## The files

| File | What it does |
|---|---|
| `campaign.slurm.sh` | The GPU job: the model server, the campaigns with their agents, the sims |
| `pipeline.slurm.sh` | A CPU job: one version, a campaign without agents, or a Python script such as `reevaluate.py` |
| `common.sh` | Shared settings and helpers, sourced by the job scripts |
| `model_profiles/<name>.sh` | One model's server settings |
| `reasoning_effort.sh` | Turns `REASONING_EFFORT` into the server's default and the prompt check |
| `stages/*.txt` | The stages files of `campaign.slurm.sh` |
| `campaign_check.py` | Judges a campaign's state after a stage |
| `reevaluate.py` | Re-evaluates a finished campaign on fresh seeds |
| `references/exp{1,2}.yml` | Fixed managers that `reevaluate.py` plays beside the versions |
| `references/exp1_rl.yml` | Experiment 1's deployed RL manager, played alone (`--references-only`) with a `PF_ARTIFACTS` that holds its model |
| `agent_shell.sh`, `noinet.py` | The agent's shell: every command under a seccomp filter without internet sockets |
| `cpu_slots.py`, `kill_job_children.py` | CPU pinning; stopping a job's processes |
| `sim_python.sh` | Python in the sim image, for the acceptance check's `validate-rule` |
| `agent_image.slurm.sh`, `vllm_image.slurm.sh` | Build the agent image and a vLLM image as SIF files |
| `download_model.sh` | Downloads weights at a pinned revision |
| `reference_sims.slurm.sh` | Recreates the reference sims' per-round data the agents read |
| `agent_check.slurm.sh`, `export_check.sh`, `load_check.slurm.sh`, `serve.slurm.sh`, `probe_endpoint.py`, `stages_selftest.slurm.sh` | Diagnostics (below) |
| `publish_vllm_cache.sh` | Publishes a warm start-up cache as a seed |

## Setting up a checkout

DAIS sets `SBATCH_EXPORT`, so a job gets none of the submitting shell's variables. Name every variable a job needs in `sbatch --export=VAR=value,...`. A variable set in front of `sbatch` is lost. Avoid `--export=ALL`: it also hands the driver the shell's `PYTHONPATH` and loaded modules. The account (`mpib_inst`) and the log path (`-o`, under the script's default `PF_SCRATCH`) are fixed in the scripts; override them on the `sbatch` command line.

The agent jobs use `PF_SCRATCH=/dais/fs/scratch/$USER/policy-finder-agents` (the default of `campaign.slurm.sh`). The CPU jobs of `pipeline.slurm.sh` default to `/dais/fs/scratch/$USER/policy-finder-pipe`. Weights live in `HF_HOME`, by default `/dais/fs/scratch/$USER/models`.

```bash
S=/dais/fs/scratch/$USER/policy-finder-agents
mkdir -p $S/logs $S/images $S/artifacts
# the code (this branch has no git-lfs files; DAIS's git has no lfs)
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/center-for-humans-and-machines/algorithmic-institutions.git <checkout>
# the sim image: a byte copy of Raven's algoinst.sif (common.sh checks its sha256)
cp <algoinst.sif> $S/images/algoinst.sif
# the model files the sims read, not in git (docs/large_files.md); they are
# bound over each snapshot's artifacts/
cp -r <a checkout that has them>/artifacts/. $S/artifacts/
# the driver's python: generate_sim_config.py, fit_surrogate.py and
# check_instance.sh import torch, numpy, scipy, scikit-learn, pandas, yaml
module load python-waterboa/2024.06          # python 3.12, numpy 1.26
python3 -m venv --system-site-packages $S/venv
$S/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

The driver runs on the host, not in the sim image: it calls `apptainer` for every sim, and Apptainer does not nest. The sim image's torch 1.11 checks each rule once more (`image_check`) before its sweep.

For the agents, also:

- **The agent image.** `algoinst_claude:opencode` (OpenCode 1.19.6) is built on the group's Hetzner host from `infra/images/Dockerfile.opencode`. Stream it as `docker save | gzip` to `$S/images/algoinst_claude_opencode.tar.gz` and convert it with `sbatch --export=ALL infra/dais/agent_image.slurm.sh`. Its sha256 is `AGENT_SIF_SHA256` in `common.sh`.
- **The vLLM images.** `sbatch --export=VLLM_TAG=v0.34.0 infra/dais/vllm_image.slurm.sh` writes `$PF_SCRATCH/images/vllm-v0.34.0.sif` (DeepSeek, GLM-5.3). Hy4 needs `VLLM_TAG=nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7`. Each profile names its image (`VLLM_SIF`) and the tag the job asserts (`EXPECT_VLLM_TAG`).
- **The weights.** `download_model.sh <repo> <revision>` on the login node, with the profile's `MODEL` and `MODEL_REV`.
- **The human data.** `experiments/2group_8agent_50ep.csv` and `experiments/pilot_random1_player_round_slim.csv` are not in git. Put them into the checkout (`scripts/fetch_large_files.py`, docs/large_files.md).
- **The reference sims' per-round data.** The agents' prompts name `plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/per_round.parquet` (exp2) and `plots/simulation/29_EXP1_reference/per_round.parquet` (exp1). They are in no checkout. `cd <checkout>; sbatch infra/dais/reference_sims.slurm.sh` recreates them on the CPUs from the unchanged configs at their own size and seed. The draws differ from the original GPU runs; the distribution is the same.

Then check the setup with the smoke stage (below).

## The pipeline on DAIS

`pipeline.slurm.sh` runs the pipeline (`scripts/policy_finder/pipeline.py`, `campaign.py`) inside one CPU job on partition `small`. It needs no model profile. Every sim runs in the unchanged sim image on the job's own cores (`scripts/policy_finder/local_cluster.py`), one single-threaded process per hyperthread, pinned. A real sweep (256 points x 500 episodes) is split into 32 parts of 4,000 episodes (`PF_LOCAL_PART_EPISODES`). A split is used only if its parts play the same games as one whole sim; `merge_sweeps.py` joins the parts. The first 2 cores (`PF_RESERVE_CORES`) run the driver.

The job refuses `instance`, `resume` and `campaign` unless `PF_SWEEP_EPISODES` and `PF_FINAL_EPISODES` are each given, as a number or as `default` (the pipeline's defaults: 500 and 2000). It prints the sizes it runs at. A version keeps the sizes it started with.

```bash
cd <checkout>
REAL="--export=PF_SWEEP_EPISODES=default,PF_FINAL_EPISODES=default"
SMOKE="--export=PF_SWEEP_EPISODES=20,PF_FINAL_EPISODES=20"
# the seed version of a one-change chain (no agent)
sbatch $REAL infra/dais/pipeline.slurm.sh instance <name> --mode single_idea --min-params 0 --max-params 0
sbatch $REAL infra/dais/pipeline.slurm.sh resume <name>
sbatch infra/dais/pipeline.slurm.sh python <script> [args]
```

Everything the pipeline keeps is in `PF_RUNS` (default `$PF_SCRATCH/pf_runs`), the run folder (below):

- the working folders, state files and logs: `worktrees/<name>/`, `worktrees/<stem>.{state.json,pipeline.log}`;
- the record: `code/` and `chains/<name>/versions/<stem>/`;
- campaign state: `campaign/<campaign>.json`;
- snapshots: `local_cluster/snapshots/<id>/tree`, where the sims also write;
- the pool's jobs: `local_cluster/jobs/local-<n>/` with `job.json` (image, threads, CPUs), `sim.log` and `status.json` (exit code, CPU, wall time, peak memory).

The job log is `$PF_SCRATCH/logs/pfpipe.<job id>.out`. A job that ends mid-version leaves the state to resume from with `resume` or `campaign`.

Snapshots take about 165 MB each by `du`, plus their sims' output (a real sweep about 100 MB). A version has two (sweep and final). When a version is scored, its results are recorded and its snapshots are removed (`local_cluster.cleanup`), unless a live pool job still runs on one. A failed version's snapshots stay for debugging.

Measured on a `small` node (48 cores, 92 pool slots): the seed of a one-change chain through all steps in 80 s at the real size; a 5-parameter rule's real sweep in 20 s and its whole version from `sweep_config` to `scored` in 80 s.

Limits of the local pool:

- **Never run one version or one campaign from two jobs at once.** The pipeline holds a POSIX lock per version, which GPFS honours across nodes, so a second pipeline waits. But a second campaign driver on the same `PF_RUNS` starts its own pipelines as soon as the first stops. The agent slots (`agent_runner.slot`) use `flock`, which may not exclude across nodes.
- A worker that cannot run its sim (a wrong `PF_POOL_CPUS`, an unusable `PF_POOL_LOCKS`, a sim that cannot start) records exit code 125. The version then fails as for any failing sim: "wrote no sweep.json in 2 jobs".
- A job is lost (no status) only when its worker was killed or died before it could record anything. A sim killed with its Slurm job (the time limit) is rerun on resume without counting as one of its two attempts; all of a step's missing parts are rerun together. A worker lost while the pipeline runs is rerun twice, 30 s apart; then the version fails with a pointer to the workers' `worker.log`. A config may lose at most 6 jobs over all resumes.
- A failed version is terminal: `resume` and `campaign` report it as "already failed". A campaign counts it as no improvement and iterates with `--after-failure`. To run it again, see "Recovery by hand".
- Some designs have no aligned split. A design with an odd number of distinct points above 16 (a rule with int params merges points) has no split into 3 or more parts with `generate_sim_config.py`'s edges. It runs as one or two single-threaded sims: 120 of the 256 possible sizes get parts above 8,000 episodes, minutes instead of about 20 s. The results are the same.
- The pool's slot locks are in `/dev/shm` (per job, node-local). A queue poll reads only `local_cluster/jobs/active/<host>/`. Folders of done or lost jobs are pruned after 7 days (`PF_LOCAL_KEEP_DAYS`), at most once an hour. A snapshot is kept while another node's index lists a job on it, unless `squeue` says that node's Slurm job is gone.

## The run folder

A run is one folder, `PF_RUNS` (one per campaign job and model; `scripts/policy_finder/run_store.py`). Git holds the code only: the pipeline makes no branches, worktrees or commits. The layout (`docs/plans/repo-restructure.md`, "Run folders"):

```
<run>/
  manifest.json            when, the code commit, whether the checkout was clean, the host,
                           the campaigns (settings, effort, tool budget, image checksums)
  code/                    the checkout's commit (git archive), once per run
  chains/<name>/
    index.json             the chain's recorded files: repo path -> sha256, version
    versions/<stem>/       manifest.json (name, version, parent, mode, setting, model,
                           status, score, every file with its sha256), instance.json,
                           rule/, notes/, scripts/, sims/configs/, sims/sweep/ (final/),
                           traces/<agent run>/, state.json, pipeline.log, report.md
  campaign/                the campaigns' state and logs
  worktrees/ exports/ local_cluster/ locks/ agent_runs/    working folders, not uploaded
```

- **The code.** The first `new_instance.sh` (or the campaign) archives the checkout's `HEAD` into `code/` (`PF_BASE` names another commit). A run keeps that code: a later job on a checkout that has moved on runs the old code and says so in its log and its preflight. New code needs a new `PF_RUNS`.
- **A working folder** (`worktrees/<name>`) is a plain copy of the paths of `scripts/policy_finder/instance_paths` from `code/`, plus the chain's own files at their repo paths. The agent's export is built from it as before.
- **The record.** The pipeline copies the rule, notes, scripts folder, sim configs, sweep and final run into the version's folder as it goes (`run_store.py record`, where git committed). A recorded file is never rewritten; the chain's shared scripts folder is recorded anew by each version. The acceptance check compares the working folder with `code/` and the record (`run_store.py changed`). A snapshot for the sims is `code/` with the chain's recorded files laid over it; its id hashes the code commit and those files. `*.parquet` is not recorded unless `PF_ARCHIVE_PARQUET=1` (a sweep's is hundreds of MB).
- **Lineage** is `parent` in a version's manifest: the version it changes.
- **At the end of a version** (scored, failed or an error) its state, log, report, transcripts and instance file are copied into its folder (`run_store.py archive-version`, safe to run again).

### Uploads to S3

S3 is the archive, not the working copy. With `PF_S3_URI` set (for example `s3://<bucket>/policy_finder/runs`), the pipeline uploads a version when it is scored or failed, and a campaign uploads the whole run at its end. A failed upload is logged and never fails a version. By hand:

```bash
PF_S3_URI=s3://<bucket>/policy_finder/runs python3 scripts/policy_finder/run_store.py sync $PF_RUNS
PF_S3_URI=... python3 scripts/policy_finder/run_store.py sync $PF_RUNS --stem <stem>   # one version
```

`sync` uploads `manifest.json`, `code/`, `chains/*/index.json`, the version folders and `campaign/` to `$PF_S3_URI/<run folder name>/`, with `aws s3 sync` or `s3cmd sync` (`PF_S3_TOOL`; default whichever is on `PATH`). The aws CLI reads `AWS_ENDPOINT_URL` and its usual credentials, s3cmd its `~/.s3cfg`. A job gets `PF_S3_URI` and the credentials' variables only through `--export` or `$PF_SCRATCH/env.sh`. Syncing again uploads only what changed. Without `PF_S3_URI` nothing is uploaded.

## Agents on DAIS

`campaign.slurm.sh` runs whole campaigns with their agents in one GPU job. vLLM serves the model of `MODEL_PROFILE` on the job's first `SERVER_GPUS` GPUs (8), on a free port with an API key of the job's own (`serve_model` and `wait_ready` of `common.sh`). The agents run OpenCode against it as Apptainer processes on the node (`scripts/policy_finder/agent_apptainer.py`). The sims run in the CPU pool as in `pipeline.slurm.sh`.

### The pieces

- **The model endpoint.** A campaign file names `model: "{env:PF_LLM_MODEL}"` and `base_url: "{env:PF_LLM_BASE_URL}"`. The export's OpenCode config (`export_instance.opencode_config`) then names provider `local`, whose URL and key (`PF_LLM_API_KEY`) OpenCode reads from its environment. The job passes the key through `APPTAINERENV_`, never on a command line, in the export, a log or the state; `opencode_run.py` redacts it from the transcripts. A campaign or instance without `base_url` is refused. A resubmitted job has a new port and key and resumes without a new export.
- **Sampling and context.** The model card's sampling settings and our output limit per model are in `export_instance.LOCAL_MODELS`. The served context, `MAX_MODEL_LEN` of the profile, goes to the export as `PF_LLM_CONTEXT`; a version that resumes keeps its export's value. OpenCode compacts with a margin: `compaction.reserved` is the output limit + 65,536, with `limit.input` set (without it OpenCode ignores the margin). It compacts at 720,896 tokens for DeepSeek, 131,072 for GLM-5.3 and 163,840 for Hy4. One step that adds more than about 65k tokens of tool output can still pass the server's context. OpenCode then compacts, or the session ends at the context (`ended_by: context_overflow`). Either way the attempt is judged by the files it left. `opencode_run.py` raises OpenCode's own 32,000-token output cap (`OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX`) to the model's output limit. A step that ends at the output limit (`finish: length`) is a failed attempt (`length_stops`).
- **The agent's container.** The export read-only at the repo path, the version's write folders writable on top, a home and `/tmp` of its own, `--containall`. Its CPUs are one group of `PF_AGENT_CPUS` hyperthreads (2), set with `taskset`. It has a wall-clock limit, `PF_AGENT_TIMEOUT` (5400 s in the campaign job; `agent_runner.py`'s default is 7200 s); the container is killed then (status `expired`). OpenCode itself is stopped 600 s earlier so that the runner can save the session. Every run's record carries both limits (`time_limit_s`, `opencode_time_limit_s`).
- **Lost runs.** A run whose job ended is `lost` and is not one of the version's attempts. After more lost runs in a row than attempts the version fails, so a run lost for a deterministic reason is not retried without end.
- **The preflight.** `preflight.py`, run by the job, checks both images against their checksums, the weights at the pinned revision, the driver's imports, every setting's agent data in the checkout, the sweep models in `PF_ARTIFACTS` and that the run folders are writable. It warns when the run folder keeps code of another commit than the checkout's, and when `PF_S3_URI` is unset; it fails when `PF_S3_URI` is set but no upload tool is on `PATH`. With the job's campaigns it also fails when a reference manager's model file is missing.
- **The agents' Python.** The agents run Python as the instance file's `python`: `python3`, the agent image's (`PF_AGENT_PYTHON`). The driver keeps its own (`PF_PYTHON`).

### The job's cores

In this order, whole cores with their hyperthreads (`cpu_slots.py`):

| Cores | Default | For |
|---|---|---|
| `SERVER_CORES` | 4 | vLLM |
| `DRIVER_CORES` | 2 | the pipeline driver |
| `AGENT_CORES` | 6 | the agents: groups of `PF_AGENT_CPUS` hyperthreads, at most `PF_AGENT_SLOTS` (4) at once |
| the rest | | the sim pool, one slot per hyperthread |

Keep `AGENT_CORES` and `PF_AGENT_SLOTS` at twice `PF_CHAINS` (both experiments run at once). Hy4 is the exception: 4 slots and 4 agent cores, because its server thrashes with more (`model_profiles/hy4-fp8.sh`). The campaigns' `parallel` then only queues versions for the slots.

### The network rule

DAIS gives users no network namespace, so the agent's container shares the node's network. What holds instead is a barrier against ordinary network use by the agent's commands, plus a transcript audit:

- OpenCode's web tools are off and nothing asks for confirmation (the image's global `opencode.json`).
- The agent's shell is `agent_shell.sh`, set as `$SHELL`, which OpenCode's bash tool runs every command with. Each command and everything it starts runs under `noinet.py`'s seccomp filter: no socket but `AF_UNIX`. OpenCode itself keeps its TCP connection to vLLM. `PF_AGENT_SHELL=none` turns the filter off.
- The filter is installed before anything a command could have written runs. The wrapper, `noinet.py`, the export with its `.opencode`, the repo's global OpenCode config and the image are read-only. The home's config folders (`.opencode`, `.config`, `.claude`, `.agents`) are empty read-only binds. The wrapper names every program by its absolute path, starts Python isolated (`-I -S`) and bash without start-up files. No host `/run`, `/tmp` or home is bound, and `--containall` hides the host's user services.
- Every finished run's transcript is scanned for network use: web tools; in shell commands `curl`, `wget`, `pip install`, `git clone`, URLs, `/dev/tcp`; network libraries in inline Python, heredocs and written scripts. The result is `network_audit` in the run's record and a line in the pipeline log. The audit reads what the agent wrote, not what ran. The filter is the control, the audit a record.

What the rule does not cover: OpenCode's own process can reach anything; a socket a process inherits or receives works through the filter; the host's abstract Unix sockets stay reachable. The run's home, its `/tmp` and the write folders stay writable from a command, and OpenCode keeps data there (`~/.local/share/opencode`, `~/.cache/opencode`, native libraries in `/tmp`), so a process OpenCode starts after a command ran (the runner's `opencode export`) could load something a command left there. `agent_check.slurm.sh` checks the rule inside the container.

### Model server failures

The job watches the server during the stages: every 30 s its process must be alive and `/health` must answer 200. After 4 failures in a row (2 minutes) it kills every process of the job. A stalled server counts as down at once: requests running, but no prompt or generated token counted in 2 checks in a row (vLLM's `/metrics`). Running versions stop as lost and resume in a new job; the job exits non-zero.

An agent run that failed while the server was unhealthy, or whose session errors are the endpoint's (no connection, a time-out, HTTP 5xx), is not one of the version's attempts. The version stops with an error, which is resumable; the campaign retries it `error_retries` times (3), then stops. The run is kept under `endpoint_runs` in the version's state. After each stage the job log has vLLM's request counters (errors and preemptions included), `/health`'s latency and the tail of its log. At its end the job writes the server's token counters to `vllm_metrics.txt` in the run folder.

## Model profiles

A profile is one file, `model_profiles/<name>.sh`, selected with `MODEL_PROFILE=<name>`. `common.sh` refuses to start without a known profile. The model's served name also needs its entry in `export_instance.LOCAL_MODELS` (sampling, output limit). The CPU jobs (`pipeline.slurm.sh`, `reference_sims.slurm.sh`, `agent_image.slurm.sh`) set `PF_NO_MODEL=1` and need none.

A profile sets:

| Variable | Meaning |
|---|---|
| `MODEL`, `MODEL_REV` | The weights' repository and pinned revision |
| `MODEL_TAG` | The model's short name in campaign prefixes |
| `VLLM_SIF`, `EXPECT_VLLM_TAG` | The vLLM image and the tag the job asserts |
| `TOOL_PARSER`, `REASONING_PARSER` | vLLM's parsers |
| `MAX_MODEL_LEN` | The served context |
| `MOE_BACKEND` | `auto` (vLLM's choice) or a backend |
| `MODEL_VLLM_ARGS` | Further vLLM arguments, before a submission's `VLLM_EXTRA` |
| `SERVER_GPUS` | Tensor parallel size |
| `READY_TIMEOUT` | Seconds until the server must answer |
| `REASONING_EFFORT_DEFAULT` | The effort a job runs at unless it sets `REASONING_EFFORT` |
| `REASONING_EFFORT_LEVELS` | `"name=budget ..."`: the efforts by name and what the model's prompt encoder renders for each |
| `REASONING_EFFORT_RANGE` | `"min max"` when the model also takes an integer effort, empty otherwise |
| `REASONING_EFFORT_PROMPT` | The rendered prompt's text for a budget, with `{budget}` |

`MAX_MODEL_LEN`, `SERVER_GPUS` and `READY_TIMEOUT` can be overridden in a submission's `--export`. `MODEL_VLLM_ENV` (environment variables for vLLM in the container) and `PROBE_MAX_TOKENS` (the endpoint probe's tokens per request, 8192 for a model with a reasoning parser) have defaults in `common.sh`.

`reasoning_effort.sh` turns the effort in force into the server's default (`--default-chat-template-kwargs {"reasoning_effort":...}`) and into `PROMPT_MUST_CONTAIN`, the text the server's rendered prompt must contain. `wait_ready` checks it on the running server before any agent starts. An effort the profile does not declare stops the job before the server starts. An effort other than the profile's default is part of the model's tag (for example `glm53-high`), so its campaigns get prefixes of their own. The job log prints the effort and its prompt text. Every agent run's record carries it (`reasoning_effort`), and `campaign_check.py` writes the efforts of a campaign's runs to `limits.json`.

Pass `REASONING_EFFORT=high` for every model. The one-change and zero-shot campaign files require it (`reasoning_effort: high`), and a campaign records its effort in its state and refuses a resume at another.

## Campaigns: one-change and zero-shot

Both modes run for both experiments at once, for the model of the job's `MODEL_PROFILE`:

| Mode | Campaign files | What runs |
|---|---|---|
| One-change | `dais-one-change-exp{1,2}.yml` | `PF_CHAINS` chains (20), each the seed (punishment = 0, no parameters) and `PF_CHANGES` changes (20); each change is built on its chain's best version so far |
| Zero-shot | `dais-zero-shot-exp{1,2}.yml` | `PF_CHAINS` independent first rules (20), one generation |

- Every agent version declares 0 to 5 parameters (`new_instance.sh`).
- Each chain runs on its own. It starts its next version as soon as its last one is scored or failed. A version that fails for good leaves the chain on its best version (`new_instance.sh --after-failure`). Generation g is every chain at version g. A resume continues each chain from its own version.
- **Acceptance.** An attempt counts when the files it left pass `check_instance.sh`: the template (the mode's headings, in order, each with text) and the rule passing `validate-rule`. This holds however the session ended, a limit included. Otherwise it is a failed attempt (`rejected` in the run's record), retried on a fresh export, three per version. A session that crashed, or left no summary from the runner, is a failed attempt even if files exist. How each session ended (`ended_by`: finished, error, tool budget, loop guard, time limit, context, output limit) is reported in `limits.json`, never as a verdict.
- The acceptance check's `validate-rule` runs in the sim image (`sim_python.sh`, torch 1.11), not in the agent's torch 2.5. A rule only the newer torch accepts is then a rejected attempt instead of a version lost at `image_check`.
- A rule that passes `validate-rule` and the image check but fails in every sweep sim (or final-run sim) in its own code fails the version, without another attempt: "the rule's code failed in the sweep sims". `campaign_check.py` counts it as the agent's failure (`rule_code_failures`), so it does not stop the stage. Any other failure at `sweep_fetch` or `final_fetch` is the infrastructure's.
- **Size.** `PF_CHAINS` (`n_fresh`, `parallel`) and `PF_CHANGES` (`generations` of the one-change files), 20 and 20 when unset. Another size joins the prefix as `-c<chains>x<changes>` (`PF_SIZE_TAG`).
- **Tool budget.** `PF_TOOL_BUDGET`: 100 calls per session, the reminder at 10 left (`PF_TOOL_WARN`). The prompt states these numbers; the job refuses others unless `PF_TOOL_BUDGET_OVERRIDE=1`.
- A campaign records its size, effort and tool budget in its state and refuses a resume with others. The log and the summary print them.
- **One `PF_RUNS` per model.** The campaign files name the model and the prefix as `{env:PF_LLM_MODEL}` and `{env:PF_MODEL_TAG}`, set by the job from the profile. One file serves every model, and each model's chains get names of their own. The state files are named after the campaign file, so each model's job needs its own `PF_RUNS`.
- **A second run** of the same campaign files, model and size takes its own `RUN_TAG` (`[a-z0-9]+`, in `--export`). It joins every prefix as `-<tag>` (`PF_RUN_TAG`), so the new run's chains never share names with the first run's. A second run needs its own `PF_RUNS` either way; give its folder a name of its own too, since it is the run's name on S3.

## Running a model

The stages files, one per purpose:

| File | Purpose |
|---|---|
| `stages/smoke.txt` | Both modes, both experiments: 2 chains of 2 changes and 2 zero-shot rules per experiment, 16 Sobol points, 20-episode sims (`dais-smoke-*.yml`). The gate `finished/1` tests the mechanics: each campaign finishes, at least one agent version scores, no run failed on the model server |
| `stages/one-change.txt` | The one-change runs at the real size |
| `stages/zero-shot.txt` | The zero-shot runs at the real size |
| `stages/resume.txt` | The resume check: the kill test, then the same smoke campaign to its end, every version scored |

A stage line is `run <expect> <sweep episodes> <final episodes> <campaign.yml> ...` or `killtest <sweep episodes> <final episodes> <campaign.yml>`. `<expect>` is `scored`, `finished` (failed versions accepted) or `finished/<n>`, which also needs at least n first-generation versions scored and no run on a failing model server. Each line runs only if the one before succeeded. The kill test starts the campaign and, once an agent has run 90 s (`KILL_AFTER`), kills every process of the job but the server (`kill_job_children.py`); the next `run` line resumes it.

A job for one model, the smoke stage first. Replace the profile, `PF_RUNS` and the cores for the other models (Hy4: `AGENT_CORES=4,PF_AGENT_SLOTS=4`):

```bash
cd <checkout>
S=/dais/fs/scratch/$USER/policy-finder-agents
N="-p gpu --qos=g0008 --gres=gpu:8 --exclusive --mem=0 -c 96 --time=24:00:00"
E=MODEL_PROFILE=glm-5.3,REASONING_EFFORT=high,PF_RUNS=$S/pf_runs_glm53
sbatch $N --export=$E,AGENT_CORES=8,PF_AGENT_SLOTS=8 \
  infra/dais/campaign.slurm.sh stages infra/dais/stages/smoke.txt
sbatch $N --export=$E,PF_CHAINS=20,PF_CHANGES=20,AGENT_CORES=40,PF_AGENT_SLOTS=40 \
  infra/dais/campaign.slurm.sh stages infra/dais/stages/one-change.txt
sbatch $N --export=$E,PF_CHAINS=20,AGENT_CORES=40,PF_AGENT_SLOTS=40 \
  infra/dais/campaign.slurm.sh stages infra/dais/stages/zero-shot.txt
```

The job exits non-zero unless `campaign_check.py` finds every campaign as its stage expects. At its end, on `scancel` and 4 minutes before the time limit (`--signal`) it stops the driver, every agent and sim of the job, then the server.

Where to look:

- the job log: `$S/logs/pf_campaign.<job id>.out`; it prints `== stage: <kind> ...` when a stage starts and `== stage ... failed` or `... stopped` when one ends badly;
- the run folder `$S/runs/pf_campaign.<job id>/`: the server's log (`vllm.log`), its token counters (`vllm_metrics.txt`), each campaign's driver log (`<campaign>.campaign.log`) and run report (`<campaign>.limits.json`);
- agent runs: `$PF_RUNS/agent_runs/apt-<n>/` (`run.json`, `stdout.log`, `stderr.log`, `status.json`, the home with OpenCode's output), their transcripts also beside the state files and, once the version ends, in its folder (`chains/<name>/versions/<stem>/traces/`).

`campaign_check.py` prints each failed version's step and reason. It reports per campaign the runs that ended at a limit (time, output, loop guard, context) and the agent run times against the time limit (quartiles, maximum, the longest run's share of OpenCode's limit), as numbers, never as a verdict.

### Resubmitting

A job cut by its time limit or a server failure is resubmitted with the same command and stages file. Each campaign resumes from its state files (`$PF_RUNS/campaign/<campaign>.json` and the versions' `$PF_RUNS/worktrees/<stem>.state.json`). A finished campaign returns at once. A kill test that was done (a marker beside the campaign's state) is skipped. Every stage is judged again, so after a passed smoke stage resubmit the run's own stages file (`one-change.txt`, `zero-shot.txt`), not `smoke.txt`.

## Re-evaluation

No stage re-evaluates in the GPU job. Afterwards, a CPU job per campaign plays every version's selected rule on common fresh seeds (`reevaluate.py`, about an hour of pool time per experiment for a one-change campaign of 420 versions). It resumes from its finished slices (`--resume`). It reads the versions' rules, final configs and results from the run folder (the version folders; `--run` names another run folder, one fetched from S3 say) and plays them on the run's code. Its result is the rule the search selected (the highest recorded score) at its re-evaluated score and standard error (`summary.json`: `selected`), with the curve over the changes (`curve.tsv`) and the reference managers of `references/<setting>.yml`:

```bash
S=/dais/fs/scratch/$USER/policy-finder-agents; R=$S/pf_runs_<model>   # the campaign job's PF_RUNS
for e in exp2:15 exp1:45; do x=${e%%:*}; k=${e##*:}
  for m in one-change zero-shot; do
    sbatch -p small --time=06:00:00 --dependency=afterany:<campaign job> -o $S/logs/%x.%j.out \
      --export=PF_SCRATCH=$S,PF_RUNS=$R infra/dais/pipeline.slurm.sh python infra/dais/reevaluate.py \
      $R/campaign/dais-$m-$x.json $R/reevaluate/dais-$m-$x --slices $k --seed 100000 \
      --references infra/dais/references/$x.yml --resume
  done
done
```

`--slices` sets the number of slices per version. Without it, `reevaluate.py` derives it from the largest recorded standard error (`--target-se`, 0.3). `limits.json` of the campaign lies beside each re-evaluation.

## Recovery by hand

- **A working folder out of step with its record.** `python3 scripts/policy_finder/run_store.py changed $PF_RUNS <name>` lists what differs; `run_store.py restore $PF_RUNS <name> [<path> ...]` puts it back as recorded. A lost working folder is made again from the run with `run_store.py new-chain $PF_RUNS <name>` (the instance file, `.claude/policy_finder.json`, is the version folder's `instance.json`).
- **Running a failed version again.** Fix the cause, then edit `$PF_RUNS/worktrees/<stem>.state.json`: set `"status"` to `"error"`, remove the jobs step (`sweep_jobs`, or `final_jobs`) from `"done"`, and delete its job lists from `"data"` (`sweep_jobs` and `sweep_jobs_lost`, or `final_jobs` and `final_jobs_lost`). `resume` then submits all of that step's sims afresh.
- **A version that keeps an error.** A version whose pipeline still has an error after `error_retries` resumes stops the campaign; that is the environment, not the agent. Fix it and resubmit.

## Diagnostics

| Script | Checks |
|---|---|
| `sbatch --export=MODEL_PROFILE=<name> infra/dais/agent_check.slurm.sh` | The agent container without a model server, on a CPU node: OpenCode starts offline, the filtered shell refuses internet sockets and runs what an agent needs (pandas, subprocesses, multiprocessing, `validate-rule`), the read-only binds hold. With `WITH_MODEL=1` on a full GPU node (its header has the command): vLLM, OpenCode sessions through the shell tool, the sampling vLLM received, that the kill test spares the server, and runs through the pipeline's backend (a run, compaction) |
| `MODEL_PROFILE=<name> bash infra/dais/export_check.sh [setting ...]` | A fresh export per setting holds every path its agent definition names, and the definition's `validate-rule` command runs in the agent's container with the instance file's values |
| `sbatch -o <log> --export=MODEL_PROFILE=<name>,REASONING_EFFORT=high,PF_SCRATCH=<scratch> infra/dais/load_check.slurm.sh` | The model's load path on one `gpudev` GPU before a full node: the `vllm serve` arguments, the model config, the tokenizer, the rendered chat with the effort's prompt text, a tool call parsed back |
| `serve.slurm.sh` | Serves the model and probes the endpoint (`probe_endpoint.py`: plain chat, tool calls streamed and not, after long inputs and histories), or keeps serving (`MODE=serve`). `SERVE_DRY_RUN=1 MODEL_PROFILE=<name> bash infra/dais/serve.slurm.sh` prints the server's command line on a login node |
| `sbatch infra/dais/stages_selftest.slurm.sh` | The stages loop with stubbed commands in a small CPU job: two healthy stages, a failing stage, a server dying mid-stage, a kill test whose campaign ends early, a kill test done in an earlier job, a stalled server, a busy server that is not stalled |
| `stages/smoke.txt`, `stages/resume.txt` | The mechanics and the resume after a kill, with the real model (above) |

`stages_selftest.slurm.sh` must run in a Slurm job: its server watch kills every process of the job's cgroup but its own.

## The server's start-up cache

The model server's start-up caches (compiled graphs, Triton, FlashInfer and DeepGEMM kernels, FlashInfer's autotuning) live in `$PF_SCRATCH/cache` by default.

With `VLLM_CACHE_SHARED=/dais/fs/scratch/$USER/vllm-cache` in a job's `--export`, every project of the user shares one folder per vLLM image and GPU type, `<that>/<image tag>/sm<compute capability>`, bound at `/vllm-cache` in the container. TileLang's and the CUDA JIT's caches go there too. The job:

- refuses a folder that is not the user's or that others can write, a umask that lets others write, and an unknown GPU type;
- names the folder in its log;
- before the server starts, fetches what the published seed `VLLM_CACHE_SEED` has and the folder lacks (default `/dais/fs/scratch/levinb/vllm-cache-seed`; empty turns it off).

`publish_vllm_cache.sh <live folder>` writes a snapshot of a warm folder into the seed, never into the live folder. Fetching someone's seed runs their compiled code under your account: the same trust as using their image.

## Known gaps

- `validate-rule` (in `check` and `image_check`) runs a rule on other input shapes than the batched sweep, so a rule can pass validation and still fail in every sweep sim. Such a version fails as the agent's failure (`rule_code_failures`).
- The agents' memory is not capped. `PF_AGENT_STEP=1` would run each agent in an `srun --overlap` step with a cap (`PF_AGENT_MEMORY_MB`); it worked on a `small` node, but on the GPU nodes the step did not find `taskset`. The backend names `taskset` and `apptainer` by absolute path, which is not tested on a GPU node, so the step path is unsupported.
- The agent slots use `flock`, which may not exclude across nodes; never run one `PF_RUNS` from two jobs.
- The network rule is a barrier, not isolation (see "The network rule").
- Hy4's output limit of 65,536 tokens has not run on a real server.
- Not verified with the shared cache: FlashInfer's file locks across nodes on GPFS, and the warm start of the v0.34 images.
