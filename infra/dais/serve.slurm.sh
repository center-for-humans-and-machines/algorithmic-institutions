#!/bin/bash -l
# Serve the model of MODEL_PROFILE (infra/dais/model_profiles/<name>.sh) with
# vLLM, tensor parallel over the profile's SERVER_GPUS, with tool calling,
# offline from the pinned weights in $HF_HOME, on a free port with an API key
# of the job's own ($PF_RUN/api_key, mode 600). MODE=probe (default) checks
# the endpoint with probe_endpoint.py and ends the job, failing if a check
# fails; MODE=serve keeps serving until the time limit and writes the URL to
# $PF_RUN/url for a client on the same node.
#
# The three profiles need a full node of 8 GPUs; give it on the command line:
#   cd <checkout>
#   sbatch --export=MODEL_PROFILE=glm-5.3,REASONING_EFFORT=high,PF_SCRATCH=<scratch> \
#     -o <log> -p gpu --qos=g0008 --gres=gpu:8 --exclusive --mem=0 -c 96 \
#     --time=01:30:00 infra/dais/serve.slurm.sh
#   # MODE=serve: add MODE=serve to --export and a longer --time
#   # the command it would start, without starting it (login node)
#   SERVE_DRY_RUN=1 MODEL_PROFILE=glm-5.3 bash infra/dais/serve.slurm.sh
#
#SBATCH -J pf_serve
#SBATCH -o /dais/fs/scratch/%u/policy-finder/logs/%x.%j.out
#SBATCH --account=mpib_inst
#SBATCH --partition=gpu1
#SBATCH --qos=g0002
#SBATCH --gres=gpu:h200:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=500000
#SBATCH --time=01:00:00

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infra/dais/common.sh"
init_run
MODE="${MODE:-probe}"
GPU_UTIL="${GPU_UTIL:-0.90}"

if [ "${SERVE_DRY_RUN:-0}" = 1 ]; then
  # shellcheck disable=SC2086  # VLLM_EXTRA: extra vllm arguments, split
  serve_model "$GPU_UTIL" "$SERVER_GPUS" "$PF_RUN/vllm.log" ${VLLM_EXTRA:-}
  exit $?
fi
assert_vllm_image
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# SERVER_GPUS (the profile's): tensor parallel
# shellcheck disable=SC2086  # VLLM_EXTRA: extra vllm arguments, split
serve_model "$GPU_UTIL" "$SERVER_GPUS" "$PF_RUN/vllm.log" ${VLLM_EXTRA:-}
wait_ready "$READY_TIMEOUT" || { log_tail 50 "$PF_RUN/vllm.log"; exit 1; }
grep -E "Model loading took|KV cache|Maximum concurrency" "$PF_RUN/vllm.log" | tail -8
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

if [ "$MODE" = probe ]; then
  health=$(curl -s -m 20 -o /dev/null -w '%{http_code}' -H "@$SERVER_AUTH_HEADER" \
    "${SERVER_URL%/v1}/health")
  echo "/health: $health"
  [ "$health" = 200 ] || exit 1
  in_vllm_image python3 /opt/dais/probe_endpoint.py \
    ${PROBE_MAX_TOKENS:+--max-tokens "$PROBE_MAX_TOKENS"} \
    --base "$SERVER_URL" --key-file "$SERVER_KEY_FILE" --model "$MODEL"
  exit $?
fi
echo "$SERVER_URL" > "$PF_RUN/url"
wait "$SERVER_PID"
