# Shared settings and helpers for the DAIS job scripts in infra/dais/.
# Sourced, not run. See docs/reports/dais_open_weight_setup.md for the measurements
# these defaults come from.
#
# Every job writes into its own run folder, $PF_RUN (init_run), never into the
# checkout: the checkout holds committed results (sweep.json files) that a
# failed sim must not be mistaken for.
#
# Prerequisites:
# the logs folder (Slurm opens the -o file before the script runs), the sim
# image, and for a job with a model the vLLM image and the weights of its
# model profile.

PF_SCRATCH="${PF_SCRATCH:-/dais/fs/scratch/$USER/policy-finder}"
PF_REPO="${PF_REPO:-/u/$USER/algorithmic-institutions-pf}"
PF_LOGS="$PF_SCRATCH/logs"
PF_HERE="${SLURM_SUBMIT_DIR:-$PF_REPO}/infra/dais"

# Site settings kept out of git (optional), sourced before the model profile.
[ -f "$PF_SCRATCH/env.sh" ] && source "$PF_SCRATCH/env.sh"

# Sim image: a byte copy of the shared algoinst.sif of the MPCDF cluster Raven
# (torch 1.11.0+cu113). It has no kernels for H200/B200, so sims run on the
# CPUs.
SIM_SIF="${SIM_SIF:-$PF_SCRATCH/images/algoinst.sif}"
SIM_SIF_SHA256="fe358c025561e9fac4831abd1f03afcdf2931ed7bb683d6a86f19a39591550ff"

# Agent image: algoinst_claude:opencode, built on the group's Hetzner host
# from infra/claude_proxy/container/CC_env/Dockerfile.opencode (Docker image
# sha256:9ad094d1..., OpenCode 1.19.6), converted by agent_image.slurm.sh.
# Used by campaign.slurm.sh.
AGENT_SIF="${AGENT_SIF:-$PF_SCRATCH/images/algoinst_claude_opencode.sif}"
AGENT_SIF_SHA256="4d3ba8cc170616c804184177ec969227ff9d014f084bcce1ba057ab485c328d4"

# Weights: Hugging Face cache layout under HF_HOME, at the profile's pinned
# revision (MODEL, MODEL_REV).
export HF_HOME="${HF_HOME:-/dais/fs/scratch/$USER/models}"

# The model: every job that serves it or runs agents against it. A job
# without a model (pipeline.slurm.sh, reference_sims.slurm.sh,
# agent_image.slurm.sh) sets PF_NO_MODEL=1 and skips this part.
if [ "${PF_NO_MODEL:-0}" != 1 ]; then
  # MODEL_PROFILE=<name>, required: the model and every setting of its server
  # (weights, revision, vLLM image, parsers, served context, MoE backend, server
  # GPUs, reasoning efforts) in infra/dais/model_profiles/<name>.sh. The served
  # context, MAX_MODEL_LEN, also goes to the agents' OpenCode config
  # (campaign.slurm.sh: PF_LLM_CONTEXT).
  _profile="${PF_HERE:-$(dirname "${BASH_SOURCE[0]}")}/model_profiles/${MODEL_PROFILE:-}.sh"
  if [ -z "${MODEL_PROFILE:-}" ] || [ ! -f "$_profile" ]; then
    echo "FATAL: set MODEL_PROFILE to one of:" \
      "$(cd "${_profile%/*}" 2>/dev/null && ls -- *.sh 2>/dev/null | sed 's/\.sh$//' | paste -sd' ' -)" \
      "(infra/dais/model_profiles/<name>.sh), not '${MODEL_PROFILE:-}'" >&2
    exit 2
  fi
  # shellcheck source=/dev/null
  source "$_profile"
  for _var in MODEL MODEL_REV MODEL_TAG VLLM_SIF EXPECT_VLLM_TAG TOOL_PARSER \
      MAX_MODEL_LEN MOE_BACKEND SERVER_GPUS READY_TIMEOUT REASONING_EFFORT_DEFAULT \
      REASONING_EFFORT_LEVELS REASONING_EFFORT_PROMPT; do
    [ -n "${!_var:-}" ] || { echo "FATAL: profile $MODEL_PROFILE sets no $_var" >&2; exit 2; }
  done
  unset _var

  # The model server's start-up caches (compiled kernels, autotuning results):
  # by default $PF_SCRATCH/cache, bound at its own path. With
  # VLLM_CACHE_SHARED=<dir> (opt-in, an absolute path of the user's own, e.g.
  # /dais/fs/scratch/$USER/vllm-cache) every project of the user shares one
  # folder per vLLM image and GPU type,
  #   <dir>/<EXPECT_VLLM_TAG made a file name>/sm<compute capability>,
  # bound at the fixed path /vllm-cache, so that entries that record absolute
  # paths (Triton's) hit from any project; TileLang's and the CUDA JIT's
  # caches, in the job's home otherwise, go there too. serve_model refuses a
  # folder that is not the user's or that others can write (its entries are
  # code the server runs), and before the server starts fetches what a
  # published seed (VLLM_CACHE_SEED, below) has and the folder lacks.
  # docs/reports/dais_open_weight_setup.md has the reasons.
  VLLM_CACHE_CAP=""
  if [ -n "${VLLM_CACHE_SHARED:-}" ]; then
    VLLM_CACHE_HOST="$VLLM_CACHE_SHARED/$(printf '%s' "$EXPECT_VLLM_TAG" | tr -c 'A-Za-z0-9._-' '_')"
    # the GPUs' compute capability (90 H200, 100 B200); not fatal here (tests
    # source this file without a GPU), but serve_model refuses an unknown one
    VLLM_CACHE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null) \
      || VLLM_CACHE_CAP=""
    VLLM_CACHE_CAP="${VLLM_CACHE_CAP%%$'\n'*}"
    VLLM_CACHE_CAP="${VLLM_CACHE_CAP//./}"
    [[ "$VLLM_CACHE_CAP" =~ ^[0-9]+$ ]] || VLLM_CACHE_CAP=""
    VLLM_CACHE_HOST+="/sm${VLLM_CACHE_CAP:-unknown}"
    VLLM_CACHE_IN=/vllm-cache
  else
    VLLM_CACHE_HOST="$PF_SCRATCH/cache"
    VLLM_CACHE_IN="$VLLM_CACHE_HOST"
  fi
  # a published, read-only copy of someone's warm cache with the same layout
  # (publish_vllm_cache.sh writes it), fetched into the user's own folder when
  # VLLM_CACHE_SHARED is set; empty turns the fetch off. Fetching runs the
  # publisher's compiled code under the user's account: the same trust as
  # using their image.
  VLLM_CACHE_SEED="${VLLM_CACHE_SEED-/dais/fs/scratch/levinb/vllm-cache-seed}"

  # MODEL_TAG, the profile's short name of the model, goes into campaign
  # prefixes (campaign.py: a file with prefix "...{env:PF_MODEL_TAG}..." serves
  # every model).
  # The profile's own vLLM arguments (MODEL_VLLM_ARGS, split on spaces): every
  # server start gets them (serve_model), before the caller's (VLLM_EXTRA, a
  # per-submission override, comes after).
  # The reasoning effort in force (REASONING_EFFORT, a submission's choice; the
  # profile's default otherwise): the server's default and the prompt the
  # server must render (PROMPT_MUST_CONTAIN, check_prompt) follow from it, and
  # an invalid one stops the job here, before the server.
  # shellcheck source=reasoning_effort.sh
  source "${PF_HERE:-$(dirname "${BASH_SOURCE[0]}")}/reasoning_effort.sh"
  resolve_reasoning_effort || exit 2
  # an effort other than the profile's default is part of the model's tag, so
  # that campaigns at another effort get prefixes (and branches) of their own
  if [ "$REASONING_EFFORT" != "$REASONING_EFFORT_DEFAULT" ]; then
    MODEL_TAG="$MODEL_TAG-$REASONING_EFFORT"
  fi
  # a profile's environment for vLLM in the container, VAR=value words split on
  # spaces (such as a longer VLLM_ENGINE_READY_TIMEOUT_S for a slow load); none
  # of the profiles sets one
  MODEL_VLLM_ENV="${MODEL_VLLM_ENV:-}"
  # paths under $PF_SCRATCH/cache in it go to the bound cache folder (with a
  # shared cache, $PF_SCRATCH/cache is not bound)
  _old_cache="$PF_SCRATCH/cache"
  MODEL_VLLM_ENV="${MODEL_VLLM_ENV//$_old_cache/$VLLM_CACHE_IN}"
  # the endpoint probe's tokens per request (probe_endpoint.py): a reasoning
  # model needs room to reason before it answers
  if [ -n "${REASONING_PARSER:-}" ]; then
    PROBE_MAX_TOKENS="${PROBE_MAX_TOKENS:-8192}"
  fi
fi

module load apptainer/1.5.2

# init_run: the job's own folder under scratch ($PF_RUN), and a cleanup trap
# that stops every background process registered in BG_PIDS.
init_run() {
  PF_RUN="$PF_SCRATCH/runs/${SLURM_JOB_NAME:-local}.${SLURM_JOB_ID:-$$}"
  mkdir -p "$PF_RUN/tmp" "$PF_LOGS"
  BG_PIDS=()
  trap cleanup EXIT
  echo "run folder: $PF_RUN"
}

cleanup() {
  local pid
  for pid in "${BG_PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
}

assert_vllm_image() {
  local tag
  tag=$(apptainer inspect "$VLLM_SIF" | sed -n 's/^ai\.vllm\.image\.tag: *//p' | head -1)
  if [ -z "$tag" ]; then  # an official image converted here: no such label
    tag="vllm/vllm-openai:v$(apptainer exec --containall --cleanenv "$VLLM_SIF" \
      python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -1)"
  fi
  if [ "$tag" != "$EXPECT_VLLM_TAG" ]; then
    echo "FATAL: $VLLM_SIF is '$tag', expected '$EXPECT_VLLM_TAG'" >&2
    return 1
  fi
  echo "vLLM image: $tag"
}

# free_port: a TCP port nothing on this node listens on right now.
free_port() {
  python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}

# vllm_hashes_key: whether the image hashes VLLM_API_KEY into its compile
# cache's key: vLLM before v0.34 (v0.25.1, the group image, does; v0.34.0
# ignores the key and VLLM_CONFIG_ROOT, envs.py compile_factors). Other tags
# (nightlies, other registries) are taken as v0.34 or later.
vllm_hashes_key() {
  [[ "$EXPECT_VLLM_TAG" =~ ^vllm/vllm-openai:v0\.([0-9]+)\. ]] \
    && (( 10#${BASH_REMATCH[1]} < 34 ))
}

# check_vllm_cache: the shared cache folder is safe to run code from: a known
# GPU type, an absolute path without ':', a umask that keeps group and others
# from writing what the server adds, and each level (the folder, the image's,
# the GPU type's) the user's own, writable, and not writable by others.
check_vllm_cache() {
  local d
  if [ -z "$VLLM_CACHE_CAP" ]; then
    echo "FATAL: VLLM_CACHE_SHARED is set, but nvidia-smi gave no compute capability" \
      "on $(hostname -s): the cache folder would not name the GPU type" >&2
    return 1
  fi
  if [[ "$VLLM_CACHE_SHARED" != /* || "$VLLM_CACHE_SHARED" == *:* ]]; then
    echo "FATAL: VLLM_CACHE_SHARED must be an absolute path without ':'" \
      "($VLLM_CACHE_SHARED)" >&2
    return 1
  fi
  if (( (8#$(umask) & 8#022) != 8#022 )); then
    echo "FATAL: the job's umask $(umask) lets group or others write the shared cache" >&2
    return 1
  fi
  (umask 022; mkdir -p "$VLLM_CACHE_HOST") || return 1
  for d in "$VLLM_CACHE_SHARED" "${VLLM_CACHE_HOST%/*}" "$VLLM_CACHE_HOST"; do
    if [ ! -O "$d" ] || [ ! -w "$d" ]; then
      echo "FATAL: the shared vLLM cache folder $d is not the user's own or not writable" >&2
      return 1
    fi
    if [ -n "$(find "$d" -maxdepth 0 -perm /022 2>/dev/null)" ]; then
      echo "FATAL: others can write the shared vLLM cache folder $d (chmod go-w)" >&2
      return 1
    fi
  done
}

# fetch_vllm_cache: copy what the published seed (VLLM_CACHE_SEED) has for
# this image and GPU type and the user's folder lacks, once per job before
# the server starts. Never fails the job: a missing seed, no
# rsync, the user's own folder, a seed others can write (refused), a busy
# lock or an rsync error only print a line. Never writes into the seed, never
# overwrites the user's entries (--ignore-existing), never copies write bits
# for others (--chmod=go-w); rsync writes each file under a temporary name
# and renames it, so a killed fetch leaves no torn file and the next job
# completes it. A mkdir lock keeps two jobs of the user from fetching at once.
fetch_vllm_cache() {
  ( set +e
    [ -n "${VLLM_CACHE_SEED:-}" ] || exit 0
    local src="$VLLM_CACHE_SEED/${VLLM_CACHE_HOST#"$VLLM_CACHE_SHARED"/}"
    local lock="$VLLM_CACHE_HOST/.fetch.lock" waited=0 t0=$SECONDS rc
    if [ ! -d "$src" ] || [ ! -r "$src" ]; then
      echo "vLLM cache seed: none readable at $src"; exit 0
    fi
    if [ "$src" -ef "$VLLM_CACHE_HOST" ] || [ "$VLLM_CACHE_SEED" -ef "$VLLM_CACHE_SHARED" ]; then
      echo "vLLM cache seed: $src is this folder"; exit 0
    fi
    command -v rsync > /dev/null || { echo "vLLM cache seed: no rsync, not fetched"; exit 0; }
    if [ -n "$(find "$src" -perm /022 -print -quit 2>/dev/null)" ]; then
      echo "WARN: vLLM cache seed $src has files others can write: not fetched"; exit 0
    fi
    until mkdir "$lock" 2> /dev/null; do
      if [ -n "$(find "$lock" -maxdepth 0 -mmin +15 2>/dev/null)" ]; then
        rmdir "$lock" 2> /dev/null; continue  # a stale lock of a killed job
      fi
      if (( waited >= 300 )); then
        echo "vLLM cache seed: another job is fetching; not fetched"; exit 0
      fi
      sleep 10; waited=$((waited + 10))
    done
    timeout 600 rsync -rlt --safe-links --ignore-existing --chmod=go-w \
      --exclude=.fetch.lock "$src/" "$VLLM_CACHE_HOST/"
    rc=$?
    rmdir "$lock"
    echo "vLLM cache seed: fetched from $src in $((SECONDS - t0)) s (rsync exit $rc)"
  ) || true
}

# log_tail <lines> <file>: the end of a server log for the job log, without
# vLLM's "non-default args" line (v0.25.1 writes a --config key there)
log_tail() {
  grep -v 'non-default args' "$2" | tail -n "$1"
}

# serve_model and wait_ready follow serve() and wait_ready() of the sister
# project ../understanding (scripts/slurm/lib/evo_common.sh, used by
# evo_dais.slurm.sh): the same image, `apptainer exec --nv`, a home that is not
# the real one (they bind the cwd as $HOME), HF_HOME on scratch, explicit
# --enable-prefix-caching, and readiness gated on /v1/models listing the model.
# Added here: offline mode, a pinned revision, tool calling, a port and an API
# key of the job's own (the partition is shared with other users' jobs).
#
# serve_model <gpu-memory-utilization> <tp> <log> [extra vllm args...]
# Starts vLLM in the background on the GPUs in CUDA_VISIBLE_DEVICES, pinned to
# SERVER_CPUS if set. Sets SERVER_PID, SERVER_PORT, SERVER_URL, SERVER_KEY_FILE and SERVER_AUTH_HEADER (both mode 600; the key
# is never printed and never on a command line: vLLM reads it from its
# environment, or, with a shared cache on an image that hashes the key
# (vllm_hashes_key), from a mode-600 config file; curl from the header file).
#
# The container: --containall, the weights read-only, a home of the job's own
# ($PF_RUN/home) and one cache folder shared by all jobs ($PF_SCRATCH/cache,
# or with VLLM_CACHE_SHARED the user's folder for this image and GPU type:
# torch.compile, Triton and FlashInfer caches are keyed by content).
#
# With SERVE_DRY_RUN=1 it prints the command it would start, and starts
# nothing.
serve_model() {
  local util="$1" tp="$2" log="$3"
  shift 3
  SERVER_PORT=$(free_port)
  SERVER_URL="http://127.0.0.1:$SERVER_PORT/v1"
  SERVER_KEY_FILE="$PF_RUN/api_key"
  SERVER_AUTH_HEADER="$PF_RUN/auth_header"
  (umask 077
   python3 -c 'import secrets; print(secrets.token_hex(24))' > "$SERVER_KEY_FILE"
   echo "Authorization: Bearer $(cat "$SERVER_KEY_FILE")" > "$SERVER_AUTH_HEADER")
  local keyconf=()
  if [ -n "${VLLM_CACHE_SHARED:-}" ]; then
    mkdir -p "$PF_RUN/home"
    check_vllm_cache || return 1
    echo "vLLM cache: $VLLM_CACHE_HOST (shared; $VLLM_CACHE_IN in the container)"
    [ "${SERVE_DRY_RUN:-0}" = 1 ] || fetch_vllm_cache
    if vllm_hashes_key; then
      # this image hashes the key into its compile cache's key (and writes
      # it there): it reads the key from a config file instead (mode 600, the
      # job's home), and logs it in its "non-default args" line, so its log
      # is mode 600 too and the scripts print it through log_tail
      (umask 077
       printf "api-key: '%s'\n" "$(cat "$SERVER_KEY_FILE")" > "$PF_RUN/home/.vllm_serve.yaml"
       [ "${SERVE_DRY_RUN:-0}" = 1 ] || : > "$log")
      keyconf=(--config "$PF_RUN/home/.vllm_serve.yaml")
    fi
  else
    mkdir -p "$PF_RUN/home" "$VLLM_CACHE_HOST"
  fi
  local pin=()
  [ -n "${SERVER_CPUS:-}" ] && pin=(taskset -c "$SERVER_CPUS")
  vllm_container "$PF_RUN/home"
  local argv=("${pin[@]}" "${CONTAINER_ARGV[@]}"
    --env CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$VLLM_SIF")
  vllm_argv "$util" "$tp" "$SERVER_PORT"
  argv+=("${VLLM_ARGV[@]}" "${keyconf[@]}" "$@")
  if [ "${SERVE_DRY_RUN:-0}" = 1 ]; then
    echo "server on $(hostname -s), log $log:"
    if [ ${#keyconf[@]} -gt 0 ]; then
      echo "  $(printf '%q ' "${argv[@]}")"
    else
      echo "  APPTAINERENV_VLLM_API_KEY=<key> $(printf '%q ' "${argv[@]}")"
    fi
  elif [ ${#keyconf[@]} -gt 0 ]; then
    "${argv[@]}" > "$log" 2>&1 &
    SERVER_PID=$!
    BG_PIDS+=("$SERVER_PID")
  else
    APPTAINERENV_VLLM_API_KEY="$(cat "$SERVER_KEY_FILE")" \
      "${argv[@]}" > "$log" 2>&1 &
    SERVER_PID=$!
    BG_PIDS+=("$SERVER_PID")
  fi
}

# vllm_container <home>: CONTAINER_ARGV, the apptainer command up to the
# GPUs and the image; with the profile's MODEL_VLLM_ENV.
vllm_container() {
  local var
  CONTAINER_ARGV=(apptainer exec --nv --containall --cleanenv
    --home "$1"
    --bind "$HF_HOME:$HF_HOME:ro"
    --bind "$VLLM_CACHE_HOST${VLLM_CACHE_SHARED:+:$VLLM_CACHE_IN}"
    --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1
    --env XDG_CACHE_HOME="$VLLM_CACHE_IN"
    --env VLLM_CACHE_ROOT="$VLLM_CACHE_IN/vllm"
    --env TRITON_CACHE_DIR="$VLLM_CACHE_IN/triton"
    --env FLASHINFER_WORKSPACE_BASE="$VLLM_CACHE_IN")
  if [ -n "${VLLM_CACHE_SHARED:-}" ]; then
    # the rest of what a start compiles, and a config root that is the same
    # for every job (v0.25.1 hashes VLLM_CONFIG_ROOT into the compile key)
    CONTAINER_ARGV+=(--env TILELANG_CACHE_DIR="$VLLM_CACHE_IN/tilelang"
      --env CUDA_CACHE_PATH="$VLLM_CACHE_IN/nv_compute"
      --env VLLM_CONFIG_ROOT="$VLLM_CACHE_IN/config" --env VLLM_NO_USAGE_STATS=1)
  fi
  for var in ${MODEL_VLLM_ENV:-}; do
    CONTAINER_ARGV+=(--env "$var")
  done
}

# vllm_argv <util> <tp> [<port>]: VLLM_ARGV, the `vllm serve` command
# without the caller's arguments; with a port, the API's address and port.
vllm_argv() {
  VLLM_ARGV=(vllm serve "$MODEL" --revision "$MODEL_REV")
  [ -n "${3:-}" ] && VLLM_ARGV+=(--host 127.0.0.1 --port "$3")
  # shellcheck disable=SC2206  # MODEL_VLLM_ARGS: split on spaces
  VLLM_ARGV+=(--tensor-parallel-size "$2"
    --gpu-memory-utilization "$1"
    --max-model-len "$MAX_MODEL_LEN"
    --enable-prefix-caching --enable-prompt-tokens-details
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER"
    ${REASONING_PARSER:+--reasoning-parser "$REASONING_PARSER"}
    $([ "$MOE_BACKEND" = auto ] || echo --moe-backend "$MOE_BACKEND")
    ${MODEL_VLLM_ARGS:-})
}

# server_alive: the server's process (SERVER_PID) runs
server_alive() {
  kill -0 "$SERVER_PID" 2>/dev/null
}

# server_progress: vLLM's /metrics text on stdin; prints "<requests running>
# <prompt tokens> <generated tokens>", summed over the metrics' labels (0
# where a metric is missing). Two readings with requests running and the
# same token counts mean the engine made no progress in between
# (campaign.slurm.sh's server watch).
server_progress() {
  awk '/^vllm:num_requests_running[{ ]/ {r += $NF}
       /^vllm:prompt_tokens_total[{ ]/ {p += $NF}
       /^vllm:generation_tokens_total[{ ]/ {g += $NF}
       END {printf "%d %.0f %.0f\n", r, p, g}'
}

# wait_ready <timeout s>: until OUR server answers: /v1/models lists $MODEL
# with our key and refuses a request without it (401), so another job's
# server on the same port cannot pass. Prints the load time.
wait_ready() {
  local timeout="$1" t0=$SECONDS code
  while (( SECONDS - t0 < timeout )); do
    if ! server_alive; then
      echo "FATAL: vLLM exited during start-up" >&2
      return 1
    fi
    if curl -sf -m 10 -H "@$SERVER_AUTH_HEADER" "$SERVER_URL/models" 2>/dev/null \
        | grep -qF "\"$MODEL\""; then
      code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$SERVER_URL/models")
      if [ "$code" != 401 ]; then
        echo "FATAL: the server on $SERVER_PORT answers without a key ($code)" >&2
        return 1
      fi
      echo "ready after $(( SECONDS - t0 )) s on port $SERVER_PORT"
      check_prompt || return 1
      return 0
    fi
    sleep 5
  done
  echo "FATAL: not ready after $timeout s" >&2
  return 1
}

# check_prompt: with PROMPT_MUST_CONTAIN set (a profile), the prompt the
# server renders for a plain chat request, defaults included (such as a
# reasoning effort set by --default-chat-template-kwargs), must contain it:
# /tokenize with the chat, then /detokenize. Prints the rendered prompt's
# start either way.
check_prompt() {
  [ -n "${PROMPT_MUST_CONTAIN:-}" ] || return 0
  python3 - "$SERVER_URL" "$SERVER_KEY_FILE" "$MODEL" "$PROMPT_MUST_CONTAIN" <<'EOF'
import json, sys, urllib.request
base, key_file, model, want = sys.argv[1:5]
key = open(key_file).read().strip()

def post(path, body):
    req = urllib.request.Request(base.rsplit("/v1", 1)[0] + path, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}",
                                  "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

tokens = post("/tokenize", {"model": model, "add_generation_prompt": True,
                            "messages": [{"role": "user", "content": "Say ok."}]})["tokens"]
prompt = post("/detokenize", {"model": model, "tokens": tokens})["prompt"]
print("rendered prompt:", repr(prompt[:300]), flush=True)
if want not in prompt:
    print(f"FATAL: the server's prompt lacks {want!r}", file=sys.stderr)
    sys.exit(1)
print(f"the server's prompt has {want!r}")
EOF
}

# in_vllm_image <command...>: a client (probe, benchmark) in the vLLM image,
# with the run folder and this folder's scripts visible.
in_vllm_image() {
  apptainer exec --containall --cleanenv \
    --bind "$PF_RUN" --bind "$PF_HERE:/opt/dais:ro" \
    "$VLLM_SIF" "$@"
}

# in_sim_image <command...>: run a command in the sim image, set up as the
# image's own job template sets it up (the repo at /opt/algorithmic-institutions,
# its PATH and PYTHONPATH), with no GPU. The checkout is read-only (REPO_MODE=rw to write configs into it); only the run
# folder is writable; this folder's scripts are at /opt/dais. SIM_THREADS
# (default 1, the cheapest shape per CPU) sets the OMP/MKL threads, which
# torch 1.11 honours (the sim itself does not set them).
in_sim_image() {
  sim_argv
  "${SIM_ARGV[@]}" "$@"
}

# sim_argv: the apptainer command line of in_sim_image, in SIM_ARGV.
sim_argv() {
  SIM_ARGV=(apptainer exec --containall --cleanenv --writable-tmpfs
    --no-mount cwd,tmp,bind-paths
    --bind "$PF_RUN/tmp:/tmp"
    --bind "$PF_REPO:/opt/algorithmic-institutions:${REPO_MODE:-ro}"
    --bind "$PF_RUN"
    --bind "$PF_HERE:/opt/dais:ro"
    --env PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin
    --env PYTHONPATH=/opt/algorithmic-institutions/src
    --env PYTHONDONTWRITEBYTECODE=1)
  SIM_ARGV+=(--env CUDA_VISIBLE_DEVICES=)
  SIM_ARGV+=(--env "OMP_NUM_THREADS=${SIM_THREADS:-1}" --env "MKL_NUM_THREADS=${SIM_THREADS:-1}")
  SIM_ARGV+=(--pwd /opt/algorithmic-institutions "$SIM_SIF")
}

# simulate <config> <label>: `python -m aimanager simulate <config>` on the
# CPUs, pinned to SIM_CPUS if set; prints one SIM line (exit code, wall, user
# and system CPU seconds, peak RSS) and returns the sim's exit code.
simulate() {
  local cfg="$1" label="$2" timing rc=0
  local pin=() argv
  [ -n "${SIM_CPUS:-}" ] && pin=(taskset -c "$SIM_CPUS")
  sim_argv
  argv=("${SIM_ARGV[@]}")
  timing=$(mktemp -p "$PF_RUN/tmp")
  /usr/bin/time -o "$timing" -f "wall=%e user=%U sys=%S maxrss_kb=%M" \
    "${pin[@]}" "${argv[@]}" python -m aimanager simulate "$cfg" \
    > "$PF_RUN/$label.log" 2>&1 || rc=$?
  echo "SIM $label rc=$rc threads=${SIM_THREADS:-1} cpus=${SIM_CPUS:-all} $(tail -1 "$timing")"
  rm -f "$timing"
  return "$rc"
}
