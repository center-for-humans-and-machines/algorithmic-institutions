#!/bin/bash -l
# Label every collected version with one model: vLLM serves the model of
# MODEL_PROFILE on the job's GPUs (common.sh serve_model, wait_ready and the
# server watch, as in campaign.slurm.sh), scripts/policy_finder/labeling/rate.py
# rates LABEL_VERSIONS against it, then the server stops. One job per rating
# model; a resubmission resumes (rate.py skips versions rated with the same
# rulebook). See scripts/policy_finder/labeling/README.md.
#
#   cd <checkout>
#   S=/dais/fs/scratch/$USER/policy-finder-labeling
#   sbatch -p gpu --qos=g0008 --gres=gpu:8 --exclusive --mem=0 -c 96 --time=04:00:00 \
#     --export=MODEL_PROFILE=deepseek-v4.1-flash-1017,REASONING_EFFORT=high,LABEL_VERSIONS=$S/versions.jsonl \
#     infra/dais/labeling.slurm.sh
#
# PF_SCRATCH (default /dais/fs/scratch/$USER/policy-finder-labeling) needs
# logs/, images/ with the profile's vLLM image (a link to another scratch
# folder's images/ will do) and, for the default model, env.sh with VLLM_SIF.
# Ratings go to LABEL_OUT/<model tag>.jsonl (default $PF_SCRATCH/ratings).
# LABEL_WORKERS (32) requests at once; LABEL_MAX_TOKENS (32768) per answer.
# Exit 3 when the model server went down (the server watch), 1 when a version
# got no answer from it.
#
#SBATCH -J pf_label
#SBATCH -o /dais/fs/scratch/%u/policy-finder-labeling/logs/%x.%j.out
#SBATCH --account=mpib_inst
#SBATCH --partition=gpu1
#SBATCH --qos=g0002
#SBATCH --gres=gpu:2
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
SERVER_GPUS="${SERVER_GPUS:-$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | wc -l)}"
# shellcheck disable=SC2086  # VLLM_EXTRA: extra vllm arguments, split
serve_model "${GPU_UTIL:-0.90}" "$SERVER_GPUS" "$PF_RUN/vllm.log" ${VLLM_EXTRA:-}
echo "model $MODEL@$MODEL_REV${MODEL_PROFILE:+ (profile $MODEL_PROFILE)}, image $VLLM_SIF," \
  "tensor parallel $SERVER_GPUS, reasoning effort ${REASONING_EFFORT:-none}"
wait_ready "${READY_TIMEOUT:-1800}" || { log_tail 50 "$PF_RUN/vllm.log"; exit 1; }
SERVER_DOWN="$PF_RUN/server_down"
watch_server &
BG_PIDS+=($!)

rc=0
t0=$SECONDS
python3 scripts/policy_finder/labeling/rate.py --base-url "$SERVER_URL" \
  --key-file "$SERVER_KEY_FILE" --model "$MODEL" --versions "$LABEL_VERSIONS" \
  --out "$LABEL_OUT/$MODEL_TAG.jsonl" --workers "${LABEL_WORKERS:-32}" \
  --max-tokens "${LABEL_MAX_TOKENS:-32768}" &
RATE_PID=$!
wait "$RATE_PID" || rc=$?
echo "rate.py exit $rc after $(( SECONDS - t0 )) s"
server_report
if [ -e "$SERVER_DOWN" ]; then echo "the model server went down"; rc=3; fi
exit "$rc"
