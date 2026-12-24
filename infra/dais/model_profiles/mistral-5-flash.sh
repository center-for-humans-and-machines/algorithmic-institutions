# Model profile (common.sh MODEL_PROFILE): Mistral 5 Flash Preview
# (mistralai/NemoChonk-Flash-422B-A24B-Preview, released 2026-12-17), "Mistral
# 5 Ecosystem Open-Weight License" (modified MIT; a separate agreement only for
# Model-as-a-Service businesses or revenue above USD 1 billion), ungated.
# 422.1B MoE, 24.1B active (512 routed experts, top 10, plus a shared one),
# 92 sublayers, a Gated DeltaProduct linear-attention / sparse MQA hybrid, a
# Pixtral vision encoder we do not use, 3-token MTP. One checkpoint: BF16
# trunk, MXFP4 routed experts, 258 GB in 13 shards of Mistral's own format
# (params.json, tekken.json v15; no config.json), pinned revision.
#
# vLLM: no release serves it. PR #75326 merged it on 2026-12-18 (after
# v0.35.0; not in v0.36.0rc2; the recipe names 0.37.0), so: the nightly at
# commit 82b5942d (2026-12-24), which also has the MTP fix #75718 and the
# B200 MoE tactics #76631, built by vllm_image.slurm.sh
# (VLLM_TAG=nightly-<sha>). Move to the first release that has it.
#
# Model card: temperature 1.0, top_p 1.0 (export_instance.LOCAL_MODELS) and
# min_p 0.005, which vLLM does not apply by itself and OpenCode does not
# send: the server's default (--override-generation-config below).
MODEL=mistralai/NemoChonk-Flash-422B-A24B-Preview
MODEL_REV=5941d164b2d55751022d52304750b9878eafac29
# the campaign prefixes' model tag ({env:PF_MODEL_TAG}, where a branch uses it)
MODEL_TAG=mistral5
VLLM_SIF="$PF_SCRATCH/images/vllm-nightly-82b5942db880fba1fd35c972430a595aee493556.sif"
EXPECT_VLLM_TAG=vllm/vllm-openai:nightly-82b5942db880fba1fd35c972430a595aee493556
TOOL_PARSER=mistral
REASONING_PARSER=mistral
# The card's command: Mistral's tokenizer (mistral-common, no chat template)
# and config format, the MTP drafter of the checkpoint. --load-format mistral
# instead of the card's runai_streamer (its stated alternative). The image's
# mistral-common is 1.13.1 and reads tekken v15.
MODEL_VLLM_ARGS='--tokenizer-mode mistral --config-format mistral --load-format mistral --speculative-config {"method":"mtp","num_speculative_tokens":3} --override-generation-config {"min_p":0.005}'
# The model takes 1,048,576 positions. Served 262,144 with an output limit of
# 65,536 (LOCAL_MODELS), as GLM-5.3: OpenCode compacts at 131,072.
# Measured on 4 B200 at 0.90 (job 1181975): vLLM chose its own sparse-MQA
# backend on FlashMLA's SM100 kernels and a KV cache of 8,586,683 tokens
# (71.8 GiB per GPU; 32 requests of 262,144 tokens).
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MOE_BACKEND=auto
# the reasoning effort (reasoning_effort.sh): the card's low, high (its
# default) or max; thinking cannot be turned off. With Mistral's tokenizer a
# request's own chat_template_kwargs are refused (HTTP 400, vLLM #75417), but
# the server's default (--default-chat-template-kwargs) reaches mistral-common
# as the request's reasoning_effort (renderers/base.py resolve_chat_params):
# the served prompt has [MODEL_SETTINGS]{"reasoning_effort": "low"} with the
# default low (job 1181975) and "high" with high (job 1182141). mistral-common
# renders high when a request has none.
REASONING_EFFORT_DEFAULT=high
REASONING_EFFORT_LEVELS="low=low high=high max=max"
REASONING_EFFORT_RANGE=""
REASONING_EFFORT_PROMPT='"reasoning_effort": "{budget}"'
# 241 GiB of weights: the card and vLLM's recipe serve it on 4 Blackwell GPUs
# (TP 4, the tested layout; TP 8 is "not tested" in the PR). The campaign job
# takes a whole node; the other 4 GPUs stay idle. 63.1 GiB of weights per GPU.
SERVER_GPUS="${SERVER_GPUS:-4}"
# job 1181975: weights loaded in 368 s from GPFS, ready after 612 s (246 s
# with the files in the page cache, job 1182141)
READY_TIMEOUT="${READY_TIMEOUT:-3600}"
