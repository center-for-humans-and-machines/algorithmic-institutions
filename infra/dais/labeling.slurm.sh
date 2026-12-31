#!/bin/bash -l
# Label every collected version with one model: vLLM serves the model of
# MODEL_PROFILE on the job's GPUs (common.sh serve_model and wait_ready, as in
# campaign.slurm.sh), scripts/policy_finder/labeling/rate.py rates
# LABEL_VERSIONS against it, then the server stops. One job per rating model;
# a resubmission resumes (rate.py skips items rated with the same rulebook).
# See scripts/policy_finder/labeling/README.md.
#
#   cd <checkout>
#   S=/dais/fs/scratch/$USER/policy-finder-labeling/<run>
#   N="-p gpu --qos=g0008 --gres=gpu:8 --exclusive --mem=0 -c 96 --time=06:00:00 -x daisg205,daisg207,daisg210"
#   E=PF_SCRATCH=$S,LABEL_VERSIONS=$S/versions.jsonl,REASONING_EFFORT=high,VLLM_CACHE_SHARED=/dais/fs/scratch/$USER/vllm-cache
#   sbatch $N -J pf_label_dsv41 -o $S/logs/%x.%j.out \
#     --export=$E,MODEL_PROFILE=deepseek-v4.1-flash-1017 infra/dais/labeling.slurm.sh
#   sbatch $N -J pf_label_glm53 -o $S/logs/%x.%j.out \
#     --export=$E,MODEL_PROFILE=glm-5.3,LABEL_WORKERS=20 infra/dais/labeling.slurm.sh
#   sbatch $N -J pf_label_mistral5 -o $S/logs/%x.%j.out \
#     --export=$E,MODEL_PROFILE=mistral-5-flash infra/dais/labeling.slurm.sh
#
# PF_SCRATCH (default /dais/fs/scratch/$USER/policy-finder-labeling) needs
# logs/ and images/ with the profile's vLLM image (a link to the campaign
# scratch folder's images/ will do). Ratings go to LABEL_OUT/<model tag>.jsonl
# (default $PF_SCRATCH/ratings). LABEL_WORKERS (32) requests at once (GLM-5.3:
# 20); LABEL_MAX_TOKENS (32768) per answer. The server takes the profile's
# SERVER_GPUS (Mistral-5-Flash: 4; the others 8).
# Exit 3 when the model server went down (the server watch), 1 when an item
# got no answer from it.
#
#SBATCH -J pf_label
#SBATCH -o /dais/fs/scratch/%u/policy-finder-labeling/logs/%x.%j.out
#SBATCH --account=mpib_inst
#SBATCH --partition=gpu1
#SBATCH --qos=g0002
#SBATCH --gres=gpu:2
#SBATCH --constraint=hopper|blackwell
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=480000
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120

set -euo pipefail
export PF_SCRATCH="${PF_SCRATCH:-/dais/fs/scratch/$USER/policy-finder-labeling}"
export PF_REPO="${PF_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PF_REPO/infra/dais/common.sh"
init_run
cd "$PF_REPO"
LABEL_VERSIONS="${LABEL_VERSIONS:-$PF_SCRATCH/versions.jsonl}"
LABEL_OUT="${LABEL_OUT:-$PF_SCRATCH/ratings}"
[ -s "$LABEL_VERSIONS" ] || { echo "FATAL: no versions in '$LABEL_VERSIONS'" >&2; exit 2; }
mkdir -p "$LABEL_OUT"
set +u; module load python-waterboa/2024.06; set -u  # python 3.12 for rate.py
echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse HEAD)"
echo "versions $LABEL_VERSIONS ($(wc -l < "$LABEL_VERSIONS")), ratings $LABEL_OUT/$MODEL_TAG.jsonl"

stop() {  # the rater, then the server (TERM, up to 30 s), then anything left
  trap - EXIT TERM INT
  [ -n "${RATE_PID:-}" ] && kill -TERM "$RATE_PID" 2>/dev/null || true
  cleanup
  local _
  for _ in $(seq 30); do
    kill -0 "${SERVER_PID:-0}" 2>/dev/null || break
    sleep 1
  done
  python3 "$PF_HERE/kill_job_children.py" > /dev/null 2>&1 || true
}
trap 'stop; exit 143' TERM INT
trap stop EXIT

assert_vllm_image
SERVER_DEVICES=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | head -n "$SERVER_GPUS" | paste -sd, -)
NGPU=$(tr ',' '\n' <<< "$SERVER_DEVICES" | wc -l)
# shellcheck disable=SC2086  # VLLM_EXTRA: extra vllm arguments, split
CUDA_VISIBLE_DEVICES="$SERVER_DEVICES" \
  serve_model "${GPU_UTIL:-0.90}" "$NGPU" "$PF_RUN/vllm.log" ${VLLM_EXTRA:-}
echo "model $MODEL@$MODEL_REV${MODEL_PROFILE:+ (profile $MODEL_PROFILE)}, image $VLLM_SIF," \
  "GPUs $SERVER_DEVICES (tensor parallel $NGPU), reasoning effort $REASONING_EFFORT"
wait_ready "$READY_TIMEOUT" || { log_tail 50 "$PF_RUN/vllm.log"; exit 1; }

# server_report: vLLM's request counters and the log's tail; never fails
server_report() {
  (
    set +e +o pipefail
    echo "-- model server at $(date +%T): $(server_alive && echo alive || echo DEAD)"
    curl -s -m 20 -H "@$SERVER_AUTH_HEADER" "${SERVER_URL%/v1}/metrics" 2>/dev/null \
      | grep -E '^vllm:(request_success_total|generation_tokens_total|prompt_tokens_total|num_preemptions_total)' \
      | sed 's/model_name="[^"]*"//; s/^/   metrics /'
    log_tail 3 "$PF_RUN/vllm.log" | cut -c1-300 | sed 's/^/   vllm.log | /'
  ) || true
}

# the server watch (campaign.slurm.sh's, shorter): every 30 s the server's
# process must run and /health answer 200, and requests running must make
# progress (server_progress); after 4 failed checks, or 2 without progress,
# the server is down: the rater is stopped (a resubmission resumes)
SERVER_DOWN="$PF_RUN/server_down"
watch_server() {
  local bad=0 stalled=0 last="" now running
  while sleep 30; do
    now=$(curl -s -m 20 -H "@$SERVER_AUTH_HEADER" "${SERVER_URL%/v1}/metrics" 2>/dev/null \
      | server_progress)
    running=${now%% *}
    if (( running > 0 )) && [ "${now#* }" = "${last#* }" ]; then
      stalled=$(( stalled + 1 ))
    else
      stalled=0
    fi
    last="$now"
    if (( stalled >= 2 )); then
      bad=4
    elif server_alive && [ "$(curl -s -m 20 -o /dev/null -w '%{http_code}' \
        -H "@$SERVER_AUTH_HEADER" "${SERVER_URL%/v1}/health")" = 200 ]; then
      bad=0
    else
      bad=$(( bad + 1 ))
      echo "[$(date +%T)] model server check failed ($bad/4)"
    fi
    if (( bad >= 4 )); then
      echo "[$(date +%T)] FATAL: the model server is down or stalled" | tee "$SERVER_DOWN"
      [ -n "${RATE_PID:-}" ] && kill -TERM "$RATE_PID" 2>/dev/null
      return 0
    fi
  done
}

rc=0
t0=$SECONDS
python3 scripts/policy_finder/labeling/rate.py --base-url "$SERVER_URL" \
  --key-file "$SERVER_KEY_FILE" --model "$MODEL" --versions "$LABEL_VERSIONS" \
  --out "$LABEL_OUT/$MODEL_TAG.jsonl" --workers "${LABEL_WORKERS:-32}" \
  --max-tokens "${LABEL_MAX_TOKENS:-32768}" &
RATE_PID=$!
watch_server &
BG_PIDS+=($!)
wait "$RATE_PID" || rc=$?
echo "rate.py exit $rc after $(( SECONDS - t0 )) s"
server_report
if [ -e "$SERVER_DOWN" ]; then echo "the model server went down"; rc=3; fi
exit "$rc"
