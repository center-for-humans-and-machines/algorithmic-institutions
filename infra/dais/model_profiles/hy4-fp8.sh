# Model profile (common.sh MODEL_PROFILE): Tencent Hy4, FP8 checkpoint
# (tencent/Hy4-FP8), Tencent Hy License 1.0 (Apache 2.0 with a separate
# licence only for MaaS businesses above US$50M revenue or 100M MAU; internal
# use exempt), ungated, 786 GB of block-FP8 weights (about 1.57 TB of GPFS
# quota), pinned revision. 770B MoE, 49B active, gated sparse MLA (DSA with
# IndexCache) with a learnable attention sink, plus a 1.23B vision encoder we
# do not use (it loads anyway) and the built-in DFly2 drafter (not enabled).
#
# vLLM: no release serves it. The checkpoint is HYV4VLForConditionalGeneration,
# which v0.34.0 does not register (vLLM PR #68296, 2026-11-19); the recipe
# (recipes/models/tencent/Hy4.yaml) names 0.35.0 as the first release. The
# model card's vllm/vllm-openai:hy4 image (2026-11-20 03:08) predates the
# streaming fix of the hy_v4 reasoning parser (#68689, 2026-11-20 14:09), and
# OpenCode streams. So: the nightly at commit 70b67cf8 (2026-11-28), built by
# vllm_image.slurm.sh (VLLM_TAG=nightly-<sha>). Move to v0.35.0 once released.
#
# Model card: temperature 0.9, top_p 1.0 (export_instance.LOCAL_MODELS).
# B200 only (H200 untested; it had a FlashMLA fix for SM90 after the hy4 image).
MODEL=tencent/Hy4-FP8
MODEL_REV=78037597c0ed338334957bd94f881f6853cf5dc5
# the campaign prefixes' model tag ({env:PF_MODEL_TAG}, where a branch uses it)
MODEL_TAG=hy4
VLLM_SIF="$PF_SCRATCH/images/vllm-nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7.sif"
# the image's own tag label (assert_vllm_image reads it first); vLLM reports
# itself as 0.34.1rc1.dev319+g70b67cf80 (job 993433), SIF sha256
# 1a78e3218e2881111a948da63196bdeec0dcd43feb2f3048fa07c59bbc0db6c1
EXPECT_VLLM_TAG=vllm/vllm-openai:nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7
TOOL_PARSER=hy_v4
REASONING_PARSER=hy_v4
# Measured on 8 B200 at 0.90 (job 993531): vLLM chose FLASHMLA_SPARSE (the
# sink-capable path) and a BF16 KV cache by itself, 504,256 tokens in 43.5 GiB
# per GPU (the MLA cache is replicated, 92.6 KB per token). An fp8_ds_mla
# cache would hold about 1.7 times as many, and the nightly's source supports
# it with the sink, but neither the model card nor vLLM's recipe has run Hy4
# with it on NVIDIA (the recipe offers it on ROCm only), and a backend that
# cannot apply the sink disables it with a warning only, so it stays off.
# Served 294,912 with an output limit of 65,536 (LOCAL_MODELS): OpenCode
# compacts at 294,912 - 65,536 - 65,536 = 163,840, as before, and a request
# at the compaction point plus one step's tool output (65,536) plus a whole
# answer still fits the served context. Raised on 2026-11-29 from 262,144
# and 32,768: in the first real runs every failed agent attempt (23 of 138
# in pf_runs_hy4h, 71 of 132 in pf_runs_single_hy4_c5x10) was one step cut
# at 32,768 tokens, all of them reasoning (zero answer tokens), with no
# verbatim repetition (the cut reasoning compresses like prose, 99% distinct
# lines; paraphrased circling is not excluded). The
# model card states no output limit; the model takes 1,048,576 positions;
# the KV cache (504,256 tokens) holds a 294,912-token sequence. Whether
# 65,536 is enough is not known: the cut steps were stopped at 32,768.
# (Before: job 995184's smoke sessions peaked at 120k-133k and each
# compacted once at an output limit of 65,536 with 262,144 served.)
# Agent slots: 4 (PF_AGENT_SLOTS=4, AGENT_CORES=4), measured, in both steps
# (step 2: 5 chains x 10 changes per experiment, PF_CHAINS=5).
# The cache holds about 10 sessions of 50k tokens, but with 10 agents the
# server thrashed (the first real-stage job: 4 requests running and 4-6
# waiting, the cache 70-89% full, 41-95 generated tokens/s, no version done
# in 40 minutes); with 4 (job 995756, from 21:02) it runs 4 requests with
# none waiting at 260-300 tokens/s and scored 28 versions in 3.3 hours.
# The README's rule that the campaigns' parallel add up to at most the slots
# is deliberately not kept for this model: the real campaigns keep parallel
# 12 each (single-idea 20 each) over the slots, first come first served, so
# that when the tail rule ends one campaign early the other takes its slots;
# the slots only queue versions.
MODEL_VLLM_ARGS=""
MAX_MODEL_LEN="${MAX_MODEL_LEN:-294912}"
MOE_BACKEND=auto
# the reasoning effort (reasoning_effort.sh): the chat template
# (chat_template.jinja at this revision) takes high (its default) or no_think
# and raises an error on any other value; it renders
# "<|reasoning_mode:opensource|>reasoning_effort:<effort>" at the end of the
# system turn (job 993528). The campaigns run at high (Levin: high for every
# model), the model's own default.
REASONING_EFFORT_DEFAULT=high
REASONING_EFFORT_LEVELS="high=high no_think=no_think"
REASONING_EFFORT_RANGE=""
REASONING_EFFORT_PROMPT="reasoning_effort:{budget}"
# 786 GB (106.2 GiB per GPU at TP 8, job 993531): only a full node holds it
SERVER_GPUS="${SERVER_GPUS:-8}"
# job 993531: weights loaded in 1,776 s from GPFS, ready after 2,125 s
READY_TIMEOUT="${READY_TIMEOUT:-3600}"
