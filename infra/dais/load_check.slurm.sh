#!/bin/bash -l
# A model's load path on one GPU, before any weights (load_check.py): in the vLLM image, with
# the server's own container settings (common.sh vllm_container: the weights
# read-only, the profile's MODEL_VLLM_ENV) and its `vllm serve` arguments
# (vllm_argv, with the profile's MODEL_VLLM_ARGS and reasoning effort): the
# model config, the tokenizer (a repository's own code), the processing info,
# the rendered chat with the effort's prompt text, a tool call parsed back.
# vLLM needs a GPU to infer its device, nothing more. Cheap, before a
# start on full nodes:
#
#   sbatch -o <log> --export=MODEL_PROFILE=<name>,REASONING_EFFORT=<effort>,PF_SCRATCH=<scratch> \
#     infra/dais/load_check.slurm.sh
#
#SBATCH -J pf_loadcheck
#SBATCH --account=mpib_inst
#SBATCH --partition=gpudev
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --time=00:15:00

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infra/dais/common.sh"
init_run
assert_vllm_image
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/GPU /'
echo "model $MODEL@$MODEL_REV${MODEL_PROFILE:+ (profile $MODEL_PROFILE)}," \
  "effort ${REASONING_EFFORT:-none}, env: ${MODEL_VLLM_ENV:-none}"
mkdir -p "$PF_RUN/home"
if [ -n "${VLLM_CACHE_SHARED:-}" ]; then  # the user's shared cache (common.sh)
  check_vllm_cache || exit 1
  fetch_vllm_cache
else
  mkdir -p "$VLLM_CACHE_HOST"
fi
vllm_container "$PF_RUN/home"
vllm_argv 0.90 "$SERVER_GPUS"
# the arguments after `vllm serve <model>` (no --host or --port: no server)
"${CONTAINER_ARGV[@]}" --bind "$PF_HERE:/opt/dais:ro" --env CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
  "$VLLM_SIF" python3 /opt/dais/load_check.py "$MODEL" "${PROMPT_MUST_CONTAIN:-}" \
  -- "${VLLM_ARGV[@]:3}"

