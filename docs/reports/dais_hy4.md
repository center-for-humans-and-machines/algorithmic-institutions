# Tencent Hy4 (FP8) on DAIS

Serving `tencent/Hy4-FP8` as a model profile (`MODEL_PROFILE=hy4-fp8`, `infra/dais/model_profiles/hy4-fp8.sh`), beside `dais_feasibility.md`, and its campaigns at reasoning effort high. Done on 2026-11-28 under account `mpib_inst`. What is measured is marked with its job; the rest is read from the model card, the licence, vLLM's source and its recipe, and is marked as such.

## Jobs and measurements

| What | Where | Result |
|---|---|---|
| Download, `download_model.sh tencent/Hy4-FP8 78037597...` | login node, 12:23:45 to 12:27:49 | 245 shards, 786 GB apparent in 4 minutes. GPFS charges twice that (`du` 1.5 TiB; `mmlsquota` 3890 GB of 8192 before the download). |
| vLLM image, `vllm_image.slurm.sh` with `VLLM_TAG=nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7` | job 993433, `small`, 12:51 min | `vllm 0.34.1rc1.dev319+g70b67cf80`, torch 2.14.0+cu130, 9.8 GB, sha256 `1a78e321...c0db6c1`; label `ai.vllm.image.tag` = `vllm/vllm-openai:nightly-70b67cf8...`, which `assert_vllm_image` reads. Hard-linked into `policy-finder-agents/images/`. |
| CPU check in the image (a script in the job's scratch folder, not in the repo) | job 993528, `small` | `HYV4VLForConditionalGeneration` registered; parsers `hy_v4` resolve to `HYV4ToolParser` and `HYV4ReasoningParser`; the tokenizer loads offline (120,832 tokens); the chat template renders a tool-call history with both efforts; the tool parser turns the model's own tool-call syntax into one `tool_calls` entry with typed arguments (`{"command": "ls -la", "timeout_s": 30}`). |
| Serve and probe on a full node, `serve.slurm.sh` MODE=probe (the probe's old 600-token budget) | job 993531, `gpu`, 8 B200, daisg201 | Loads and answers. Weights loaded in 1,776 s (106.2 GiB per GPU, GPFS, cold page cache), engine init 231 s, ready after 2,125 s. vLLM chose `FLASHMLA_SPARSE` for all 78 layers itself (the sink-capable path), TRTLLM_RAGGED for MLA prefill, bf16, a BF16 KV cache (`kv_cache_dtype auto`): 43.5 GiB per GPU, **504,256 tokens** (92.6 KB per token, the MLA cache replicated on every GPU), "maximum concurrency for 262,144 tokens per request: 1.92x". 162.7 of 179.1 GiB used per GPU. One stream generates about 90 tokens/s; prefill about 6,500 tokens/s. Probe: chat PASS; every failed tool trial (10 of 15) ended at `finish_reason=length` with all 600 tokens spent on reasoning; the 5 trials that finished were well-formed `tool_calls`. The server log has no parser error and no malformed-tool fallback. `PROBE_MAX_TOKENS` (8192 for a reasoning model) has since fixed the budget. |
| Preflight, step 1 (`preflight.py --dais`) and the six campaign files loaded by `campaign.py` at effort high | jobs 995138, 995139, `small` | all PASS |
| Preflight, step 2 (`--campaigns`, the single-idea stages) | job 995179, `small` | all PASS (prefixes `pfs*-hy4`, references' model files present) |
| Step-1 job, smoke stage (effort high, 65,536 output then) | job 995184, `gpu`, daisg214, cancelled after the smoke stage | Ready after 1,681 s. Three agent sessions ran end to end with working tool calls (table below); `pfhy4hs1-1` scored 544.97, `pfhy4hs2-2` 64.38, `pfhy4hs2-1` failed at `image_check` (its rule's code: `"clamp_max_scalar_cpu" not implemented for 'Bool'` in torch 1.11), which the smoke gate (`scored`) would have refused. |
| Dry run of the real campaigns' start under `scheduling: lineages` | job 995529, `small`, copies of the campaign state in throwaway folders, `run_version` stubbed | A fresh start logs `scheduling lineages, 7 generations, stop_when_finished 0.75`; a state begun under generations resumes under lineages with both changes in `setting_changes`. |

## Read from documentation (not measured)

- **Checkpoint:** `tencent/Hy4-FP8` at revision `78037597c0ed338334957bd94f881f6853cf5dc5`, ungated, block FP8 W8A8 (compressed-tensors, 128 x 128 blocks; `lm_head`, the vision tower, layer 0's attention and the indexer projections in BF16). Architecture `HYV4VLForConditionalGeneration`: 770B MoE with 49B active, 78 layers, gated sparse MLA (DSA, top-2048, IndexCache) with a learnable attention sink, iHC, a 1.23B ViT and a 3.3B DFly2 drafter (model card).
- **Licence:** Tencent Hy License 1.0, Apache 2.0 with Section 10 added: a separate licence is needed only by a MaaS business with more than US$50M revenue or 100M monthly users, and 10.3 exempts internal use. No territorial exclusion. Research use at MPIB is allowed.
- **vLLM:** no release serves it. v0.34.0 registers only the text-only `HYV4ForCausalLM` of Hy4-preview; the VL class came with PR #68296 (2026-11-19), and vLLM's recipe names 0.35.0 as the first release. The card's `vllm/vllm-openai:hy4` image (2026-11-20 03:08) predates PR #68689, which rewrote the streaming path of the `hy_v4` reasoning parser. Hence the nightly at `70b67cf8`; move to v0.35.0 once released.
- **Sampling:** temperature 0.9, top_p 1.0 (card, `generation_config.json`).
- **Reasoning effort:** the template takes `high` (its default) or `no_think` and raises an error on anything else; it renders `<｜reasoning_mode:opensource｜>reasoning_effort:<effort>` at the end of the system turn. The profile declares both, default `high`; the campaigns run at `high` (Levin: high for every model).
- **Context:** 1,048,576 positions natively; served 262,144.

## The first agent sessions (job 995184, smoke size)

From each session's OpenCode export (`<stem>.transcripts/apt-<n>/session.json`): per assistant step, the prompt (input + cache read + cache write), the output and the reasoning tokens.

| Version | Run | Duration | Steps | Peak prompt | Output | Reasoning | Compactions |
|---|---|---|---|---|---|---|---|
| pfhy4hs1-20261128-1 | apt-1 | 22.8 min | 48 | 133,476 | 18,939 | 82,762 | 1 (at 133k) |
| pfhy4hs2-20261128-2 | apt-3 | 29.3 min | 75 | 130,413 | 24,199 | 106,380 | 1 (at 130k) |
| pfhy4hs2-20261128-1 | apt-2 | 33.6 min | 103 | 120,632 | 31,398 | 120,752 | 1 (at 92k) |

Reasoning is about 4.5 times the visible output. The largest single step was 25,902 tokens of output and reasoning. Per session: about 270k to 300k uncached input and 4.9M to 6.6M cached input tokens (the campaign summary).

**Earlier reasoning is not sent back.** OpenCode 1.19.6 does not return Hy4's earlier reasoning in the history, so the template renders earlier turns with empty think tags. Measured, not read from the source: a step's prompt grows by about the previous step's output plus the tool result, never by its reasoning. In `pfhy4hs2-2` a step with 2,185 reasoning and 1,220 output tokens is followed by 1,204 tokens of growth; in `pfhy4hs1-1` a step with 2,945 reasoning and 61 output tokens by 801. An earlier review concluded the opposite for GLM-5.3 from reading OpenCode's source; that review did not measure it, and for Hy4 the token counts show otherwise.

## Campaign settings

- **Context and compaction:** 262,144 served, output limit 32,768, so OpenCode compacts at 262,144 - 32,768 - 65,536 = 163,840 tokens. The smoke sessions peaked at 120k to 133k and each compacted once under the earlier limit of 65,536 (compaction point 131,072): two at the compaction point, one at 92k (`pfhy4hs2-1`; not at the limit, the cause not looked into); the largest step, 25,902 tokens, fits 32,768.
- **KV cache format:** an `fp8_ds_mla` cache (656 bytes per layer instead of 1,152) would hold about 866k tokens instead of 504k. The nightly's source supports it with the sink (`HYV4FlashMLASparseImpl._fp8_flash_mla_kernel` passes the sink; the base backend lists `fp8_ds_mla`). But neither the model card nor the recipe has run Hy4 with it on NVIDIA: the recipe offers it on ROCm only (PR #70004, measured on Hy4-preview), and a backend that cannot apply the sink disables it with a warning only, which would make the model answer wrongly without failing. It stays off; `MODEL_VLLM_ARGS` is empty but for the effort.
- **Agent slots: 4** (`PF_AGENT_SLOTS=4`, `AGENT_CORES=4`), measured, in both steps. The cache holds about 10 sessions of 50k tokens, and the real stage first ran with 10 agents: the server thrashed, with 4 requests running and 4 to 6 waiting, the cache 70 to 89% full, 41 to 95 generated tokens per second, and no version finished in 40 minutes. Restarted with 4 agents at 21:02 (job 995756), it runs 4 requests with none waiting at 260 to 300 tokens per second and scored 28 versions in 3.3 hours (the main session's observation). The slot is taken before an agent's clock starts (`pipeline.py`), so waiting for a slot does not count against the agent's time limit. `GPU_UTIL` stays 0.90. The campaigns keep `parallel: 12` each (single-idea: 20 each) over the slots, first come first served: the README's rule that the parallels add up to at most the slots is deliberately not kept, so that when the tail rule ends one campaign early the other takes its slots.
- **Scheduling:** the real campaigns run with `scheduling: lineages` and `stop_when_finished: 0.75` from their first submission after job 995184, without a load stage (`stages/node-hy4h-real.txt`).
- **Step 1** (branch `policy-finder-dais-hy4`): `stages/node-hy4h-2026-11-28.txt` ran its smoke stage in job 995184, which was then cancelled; the real campaigns (12 lineages, 7 generations, `top_k: 12`, 256 points, re-evaluated in the job) run from `stages/node-hy4h-real.txt`. Prefixes `pfhy4h*`, `PF_RUNS=/dais/fs/scratch/levinb/policy-finder-hy4/pf_runs_hy4h`. After a cut in the real stage: `stages/node-hy4h-real.txt`.
- **Step 2** (`stages/single-idea.txt`, branch `policy-finder-dais-single-idea-hy4`, the single-idea branch with this profile merged): prefixes `pfs*-hy4` from `MODEL_TAG=hy4`, `PF_RUNS=/dais/fs/scratch/levinb/policy-finder-hy4/pf_runs_single_hy4`, re-evaluated afterwards in CPU jobs.

## Known problems and open points

- **Loading takes 35 minutes** (2,125 s of the 3,600 s `READY_TIMEOUT`); a busier GPFS could push it closer.
- **Preemption** at 4 slots is still possible when several sessions are near their compaction point (164k each); the job log prints `vllm:num_preemptions_total` only on branches that carry the GLM engineer's change.
- **The tool calls of an agent session at effort high are not proven** beyond the probe's 5 well-formed trials: the step-1 job's smoke stage is the test.
- **Reasoning in the history** is not sent back (above): earlier turns render with empty think tags, unlike the template's `preserved_thinking` intent with tools.
- **A rule that fails in the sim image's torch 1.11** (`image_check`) is the agent's failure but stops a `scored` gate, as in the smoke stage.
- **Offline snapshot check.** The nightly's huggingface_hub refused a snapshot with skipped files (job 993479); the 7 asset files were fetched, and `download_model.sh` now fetches every file.
- **Not used:** DFly2 speculative decoding, H200, the vision encoder (loaded anyway), torch.compile (not supported for this model; CUDA graphs run FULL_DECODE_ONLY).
