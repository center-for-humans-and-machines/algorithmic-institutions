# PARKED (Levin, 2026-11-29): not run. On the development build below it
# serves and passes its smoke and load stages, but the engine dies under real
# load with an index error in the model's state code (jobs 1000214 and
# 1000906; the second with prefix caching off, so that is not the cause).
# Retry when a released vLLM supports the model.
#
# Model profile (common.sh MODEL_PROFILE): Kimi K3.1 Pro, the official
# checkpoint, on TWO nodes of 8 B200. Kimi K3.1 Pro licence (modified MIT;
# research use allowed), ungated, pinned revision. See
# docs/reports/dais_kimi_k31_pro.md.
#
# 1,561,293,160,568 bytes (1,454 GiB): routed experts MXFP4, the rest BF16
# (KimiK31ForConditionalGeneration: 93 layers, 69 KDA + 24 gated DSA, 896
# experts with top-16). One node does not hold it: at TP 8 about 191 GiB of
# weights per GPU against 179 GiB. On two nodes, TP 8 on each and pipeline
# parallel over both (as NVIDIA's Dynamo recipe and InferenceX run it on 16
# B200), about 96 GiB per GPU.
#
# The image: the build the vLLM recipe's only pipeline-parallel Kimi K3.1
# configuration pins (recipes.vllm.ai, preset gb200_agentx_pd_pp2:
# kimi-k31-arm64-cu135-7074371), its x86_64 twin
# vllm/vllm-openai:kimi-k31-x86_64-cu135-7074371 (Docker Hub digest
# sha256:deac50a4f304..., label inferactinc/dev:vllm-kimi-k31-pp2-pd-66027;
# vLLM 0.13.0rc2.dev13845+g70743717f, torch 2.16 cu134), converted by
# vllm_image.slurm.sh (SIF sha256 609c6338e26e...). The recipe asks for vLLM
# >= 0.35, unreleased. vLLM 0.34.0 loads the weights but cannot start the
# engine with TP 8 x PP 2 (job 999604): the KDA state raises the KV block to
# 1536 tokens, the only layout its backends share (BLHNC) cannot split that
# into the DSA indexer's 64-token kernel blocks, LBNHC is refused and
# --block-size 64 is overridden (load_check.slurm.sh with ENGINE_VARIANTS,
# jobs 999803, 999847). The same parsers, multi-node options (--nnodes,
# --node-rank, --master-addr, --headless) and efforts as 0.34.0.
# Card: temperature 1.0, top_p 0.95 (export_instance.LOCAL_MODELS; its
# generation_config.json sets none), reasoning effort max for its results.
MODEL=moonshotai/Kimi-K3.1-Pro
MODEL_REV=80aff651e9b2d2f5b9f70f92a0a7a77054418e16
VLLM_SIF="$PF_SCRATCH/images/vllm-kimi-k31-x86_64-cu135-7074371.sif"
# the image's own label ai.vllm.image.tag (assert_vllm_image)
EXPECT_VLLM_TAG=inferactinc/dev:vllm-kimi-k31-pp2-pd-66027-x86_64-cu135-7074371
TOOL_PARSER=kimi_k3
REASONING_PARSER=kimi_k3
# 1M natively. KV cache: FP8 (as NVIDIA's evaluations), 16,992 bytes per token
# and GPU at TP 8 over the 24 DSA layers (vLLM's blog), half that per GPU
# with each pipeline stage holding 12; with about 45 GiB per GPU left at 0.90,
# about 5M tokens
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MOE_BACKEND=auto
# --trust-remote-code for the repository's tokenizer; text only (no vision
# encoder); the KDA state in float32 as in the recipe; no FlashInfer
# autotuning at start (as every recipe command: it "would otherwise add about
# two hours to startup"; the engine check spent its last 13 of 15 minutes in it)
MODEL_VLLM_ARGS='--trust-remote-code --language-model-only --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float32 --max-num-seqs 32 --no-enable-flashinfer-autotune'
# the reasoning effort (reasoning_effort.sh): a submission's REASONING_EFFORT,
# by default max, the card's for its results; the campaigns run at high
# (Levin, 2026-11-28: high for every model). vLLM's kimi_k3 renderer
# (renderers/kimi_k3.py) passes reasoning_effort to the chat encoder as
# thinking_effort and accepts, for kimi_k31, low, medium, high and max
# (_K31_THINKING_EFFORTS; none turns thinking off and is not offered); the
# repository's encoder writes "Now the system is invoked with
# `thinking_effort=<effort>`." into the prompt (docs/reports/dais_kimi_k31_pro.md),
# checked on the running server
REASONING_EFFORT_DEFAULT=max
REASONING_EFFORT_LEVELS="low=low medium=medium high=high max=max"
REASONING_EFFORT_RANGE=""
REASONING_EFFORT_PROMPT="thinking_effort={budget}"
# two nodes: TP 8 on each, pipeline parallel over the two; vLLM's own traffic
# and NCCL's bootstrap over IP on InfiniBand, NCCL's data over InfiniBand
SERVER_NODES="${SERVER_NODES:-2}"
SERVER_GPUS="${SERVER_GPUS:-8}"
SERVER_NET_IF="${SERVER_NET_IF:-ib0}"
# loading about 780 GB per node from GPFS (DeepSeek's 476 GB took 526 s on
# one node), then compilation and CUDA graphs: the engine's own start-up
# limit (600 s by default) and the job's both an hour and a half
# The repository's own code (--trust-remote-code: its tokenizer) is copied by
# transformers into HF_MODULES_CACHE, by default $HF_HOME/modules, which the
# server mounts read-only (job 999501: "Read-only file system:
# '/dais/fs/scratch/levinb/models/modules'"); tiktoken caches the tokenizer's
# vocabulary under TIKTOKEN_CACHE_DIR (else /tmp). Both in the jobs' writable
# cache ($PF_SCRATCH/cache, bound on every node; with VLLM_CACHE_SHARED,
# common.sh moves them to the shared folder), the weights stay read-only.
MODEL_VLLM_ENV="VLLM_ENGINE_READY_TIMEOUT_S=5400"
MODEL_VLLM_ENV+=" HF_MODULES_CACHE=$PF_SCRATCH/cache/hf_modules"
MODEL_VLLM_ENV+=" TIKTOKEN_CACHE_DIR=$PF_SCRATCH/cache/tiktoken"
READY_TIMEOUT="${READY_TIMEOUT:-5400}"
