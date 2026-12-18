#!/bin/bash
# `python` in the sim image (PF_SIM_SIF: torch 1.11, as the sims and
# image_check run), in the current folder, without a GPU. The open-weight
# acceptance check runs validate-rule with it (pipeline.Version.accept sets
# PF_VALIDATE_PYTHON for check_instance.sh), so a rule the sims' torch
# rejects fails acceptance, and a fresh session follows.
set -euo pipefail
[ -n "${PF_SIM_SIF:-}" ] || { echo "sim_python.sh: set PF_SIM_SIF" >&2; exit 2; }
exec apptainer exec --containall --cleanenv --no-mount cwd,tmp,bind-paths \
  --bind "$PWD" --pwd "$PWD" --env "PYTHONPATH=${PYTHONPATH:-}" \
  --env PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin --env CUDA_VISIBLE_DEVICES= \
  --env OMP_NUM_THREADS=2 --env MKL_NUM_THREADS=2 "$PF_SIM_SIF" python "$@"
