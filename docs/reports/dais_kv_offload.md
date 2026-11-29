# KV cache offloading to CPU memory on DAIS: is it worth it, and is it available?

Study of 2026-11-29 (parts 1 and 2: measurement and availability; no test run yet). Question: can the model server keep agents' cached context in CPU memory when the GPUs run out, so that GLM-5.3 and Hy4 serve more agents at once without re-reading whole sessions?

**Short answer.** For GLM-5.3, recomputing evicted context is real but not the main cost: it is about 12-15% of the time sessions wait on the model. Most of GLM's longer sessions come from slower generation per request: it decodes at 55-64 tokens/s per request under load against DeepSeek's 113-152. DeepSeek never evicts. Hy4 at 4 agents hardly evicts: its limit is the GPU cache holding the running sessions themselves, not idle sessions' caches. Both of our vLLM images already contain native CPU offloading (`--kv-offloading-size`) and LMCache 0.5.7. They also contain "HiSparse", an experimental host-resident cache made for exactly these sparse-attention models (DSA). A quantised (FP8) cache would roughly double Hy4's capacity at no memory cost.

## What was measured, from what

| Source | GLM-5.3 | DeepSeek-V4.1-Flash | Hy4 (read only, running) |
|---|---|---|---|
| Step 1 job (free mode, 24 agents) | 995665, 6.6 h | 995532, 3.9 h | 995756 (4 agents) |
| Step 2 job (single idea) | 996751, 20 agents | 995666, 40 agents | 996790 (4 agents) |
| vLLM counters at job end (`vllm_metrics.txt`) | saved | saved (no preemption counter yet) | not yet (running) |
| vLLM periodic stats lines (every 10 s, `vllm.log`) | yes | yes | yes |
| Agent sessions (OpenCode `session.json`, per step: tokens, times, tool spans) | 154 + 195 | 119 + 425 | 133 + 134 |

The jobs did save `/metrics`, but only selected counters at the end (prompt and generated tokens, prefix-cache queries and hits, preemptions). Everything over time comes from vLLM's 10-second stats lines. The scripts are `kv_study.py` and `kv_reg.py`, in `/dais/fs/scratch/levinb/policy-finder-glm/checks/`.

## Part 1: is eviction the cause?

### Server side (vLLM counters and stats lines)

| Job | Prompt tokens received | Served from prefix cache | Recomputed (prefill) | Preemptions | Running reqs median / max | Waiting > 0 (10 s intervals) | KV use median / p90 / max | Gen tok/s, total median | Gen tok/s per running request, median |
|---|---|---|---|---|---|---|---|---|---|
| GLM step 1 | 732M | 84.0% | 117M | 13 | 9 / 24 | 1 of 1792 | 48 / 82 / 99.8% | 615 | 75 |
| GLM step 2 | 412M | 80.0% | 82M | 34 | 15 / 20 | 4 of 944 | 68 / 93 / 100% | 979 | 66 |
| DeepSeek step 1 | 832M | 98.6% | 12M | not counted | 6 / 21 | 2 of 1133 | 1.0 / 1.6 / 2.7% | 1014 | 155 |
| DeepSeek step 2 | 1925M | 98.0% | 39M | not counted | 25 / 40 | 3 of 1106 | 3.5 / 4.6 / 5.6% | 2795 | 114 |
| Hy4 step 1 (to date) | n/a | n/a | n/a | 6 in log | 4 / 4 | 95 of 4220 | 67 / 85 / 99.9% | 289 | 78 |

Requests practically never queue at the server (waiting is 0 in more than 99% of intervals), so queueing is not a cost anywhere. GLM's cache runs full; DeepSeek's never exceeds 6%.

### Session side: what the agents waited for

From every step of every session: prompt tokens sent, how many the server served from cache, tokens generated (output and reasoning), the step's duration, and the time its tools ran. A step's tokens that were not served from cache but had been sent before in the same session count as **recomputed after eviction**. A step has a few hundred new tokens per tool result, and those are necessary prefill, not recompute.

| Per session (median) | GLM step 1 | GLM step 2 | DeepSeek step 1 | DeepSeek step 2 | Hy4 step 1 | Hy4 step 2 |
|---|---|---|---|---|---|---|
| Wall time, min | 30.3 | 15.4 | 21.2 | 10.7 | 20.0 | 12.5 |
| Waiting on the model, min | 20.8 | 14.9 | 9.8 | 10.1 | 18.9 | 12.4 |
| In tools, min | 7.3 | 0.3 | 10.4 | 0.4 | 0.7 | 0.0 |
| Steps | 70 | 34 | 60 | 40 | 43 | 22 |
| Peak context, k tokens | 121 | 99 | 184 | 162 | 142 | 93 |
| Generated (output + reasoning), k tokens, mean | 77 | 55 | 89 | 68 | 87 | 60 |
| Recomputed after eviction, k tokens, mean | 650 | 340 | 0 | 0 | 20 | 0 |
| Recomputed, share of all prompt tokens | 13.8% | 16.4% | 0.0% | 0.0% | 0.6% | 0.0% |

The session totals agree with the server's counters. GLM step 1 sessions had 116.6M uncached tokens, and the server counted 117.3M recomputed.

A regression of each step's model time on its uncached and its generated tokens splits the waiting time into its causes. R² is 0.78 to 1.00. The fitted coefficient also gives the implied prefill and decode speed per request under load.

| Model time spent on | GLM step 1 | GLM step 2 | DeepSeek step 1 | DeepSeek step 2 | Hy4 step 1 |
|---|---|---|---|---|---|
| Total, h | 61.8 | 58.2 | 20.0 | 73.1 | 42.7 |
| Prefill of uncached tokens, h (share) | 10.9 (18%) | 8.6 (15%) | 0 | 0 | 0.8 (2%) |
| of which recompute after eviction, h (share of total) | 9.3 (15%) | 7.0 (12%) | 0 | 0 | about 0.1 |
| Generation, h (share) | 51.6 (83%) | 54.2 (93%) | 19.3 (97%) | 71.0 (97%) | 41.3 (97%) |
| Implied decode speed per request under load, tok/s | 64 | 55 | 152 | 113 | 78 |
| Decode speed per request with little prefill, tok/s, by requests running | 1: 119, 2: 109, 4: 102, 8: 87 | 2: 109, 8: 83, 16: 69 | 1: 198, 2: 189, 4: 199 | — | 2: 116, 4: 81 |

So, for GLM's sessions:

| Of GLM's waiting on the model (step 1, mean 24 min per session) | Minutes | Share |
|---|---|---|
| Queueing at the server | about 0 | 0% |
| Recomputing evicted context | about 3.6 | 15% |
| Prefill of new tokens | about 0.7 | 3% |
| Generation at the uncontended speed (77k tokens at 119 tok/s) | about 10.8 | 45% |
| Generation slowed by sharing the GPUs with the other agents' requests and prefills | about 9 | 37% |

GLM does not reason longer than DeepSeek: it generates 77k tokens per session against DeepSeek's 89k. It generates them more slowly. Alone it decodes at 119 tokens/s against DeepSeek's 198; at 10 to 20 concurrent requests that falls to 55-75. The recompute also slows the other requests, because prefill shares the GPUs with decode. Removing it would therefore save somewhat more than its own 15%; the size of that indirect effect is not measured.

**Inferred, not measured.** Why GLM evicts: with 24 sessions of about 50k live tokens each (peak about 120k), the 1.26M-token cache is nearly full. A session's cache is evicted while that session waits on its tools (7 minutes median in step 1, sims), and its next step recomputes it. Step 2 has almost no tool time but more concurrent long sessions, and evicts as much.

**Hy4** at 4 agents: 504k tokens of cache hold only 3.6 sessions at their 140k peak. Its limit is the cache needed by the sessions that are running, not idle sessions' caches. Offloading idle caches to CPU memory would not let it run 10 agents. Only a larger cache or a cache that does not have to stay on the GPU would (below). The thrashing at 10 agents is reported, not measured here.

### Memory: what the node has, what a token costs

| | Value | Source |
|---|---|---|
| Node RAM, B200 and H200 nodes | 2,000,000 MB (1.91 TiB) | `sinfo`, `scontrol show node` |
| A full-node job with `--mem=0` gets | all of it, `mem=2000000M` | `sacct` AllocTRES of 996751 |
| Peak RSS of a GLM job (server, agents, sims) | 992 GB (step 1), 826 GB (step 2) | `sacct` MaxRSS; probably includes the 755 GB of weights the server maps from disk (inferred) |
| Peak RSS of a DeepSeek job | about 100 GB | `sacct` MaxRSS |

| KV cache per token | GLM-5.3 | Hy4 | DeepSeek-V4.1-Flash |
|---|---|---|---|
| Cache per GPU / tokens (vLLM log) | 55.84 GiB / 1,256,064 | 43.51 GiB / 504,256 | 88.77 GiB / 49,279,377 |
| Bytes per token per GPU | 47,700 (FP8, chosen by vLLM) | 92,600 (BF16, `kv_cache_dtype=auto`) | 1,930 |
| Both are MLA, the latent replicated on all 8 GPUs | yes | yes | — |
| Host bytes per token, one copy | 47.7 KB | 92.6 KB | — |
| Host bytes per token, eight copies | 382 KB | 741 KB | — |
| Tokens in 800 GB of RAM, one copy / eight copies | 16.8M / 2.1M | 8.6M / 1.1M | — |
| One 120k-token session, one copy | 5.7 GB | 11.1 GB | — |

vLLM v0.34's native offloading stores an MLA layer's latent once on the host, written in eighths by the 8 GPU ranks (`canonical_mapping.py`: "TP-replicated latent", `num_writers = tp_size`). It falls back to one copy per rank for a layer it cannot map, and the DSA indexer's cache may be such a layer. Which applies to our models has not been checked; a startup log would show it. Even at eight copies, 800 GB holds GLM's 24 sessions at peak (24 × 120k = 2.9M tokens) only partly. At one copy it holds them many times over.

## Part 2: what the images offer

Both images were inspected directly. One is `vllm-v0.34.0.sif`, used by GLM and DeepSeek; the other is Hy4's `vllm-nightly-70b67cf8…`, which reports 0.34.1rc1.dev319.

| Route | In v0.34.0 image | In Hy4 nightly | How it is enabled | Fits these models? | Known limits |
|---|---|---|---|---|---|
| Native CPU offloading (`OffloadingConnector`) | yes | yes | `--kv-offloading-size <GiB, summed over TP ranks> --kv-offloading-backend native` | Supports MLA with TP (one copy per latent page); the DSA indexer cache may fall back to per-rank copies (not checked) | Stores every computed block to CPU and reloads on a GPU miss; helps evicted *idle* caches and preempted requests; does not enlarge the cache running requests need on the GPU |
| LMCache | lmcache 0.5.7.post1 installed | same | `--kv-offloading-backend lmcache` starts `LMCacheMPConnector`, which needs a separate LMCache server process (`tcp://localhost:5555`); its size is set there | Not checked for sparse MLA (DSA) | A second server process per job; more moving parts than native |
| HiSparse (sparse-MLA host-resident cache) | yes, experimental | yes, experimental | a `HiSparseConnector` with `host_pool_gib`, combined with `OffloadingConnector` in a `MultiConnector`; not via `--kv-offloading-size` | Made for DSA models with `index_topk`: GLM-5.3 and Hy4 both have it (2048) | Experimental, Model Runner V2; needs the hybrid KV cache manager, no pipeline or decode-context parallelism, not `cudagraph_mode=FULL`; GPU keeps a hot buffer of about 2 × top-k rows per request; only TP 8 on H200 benchmarked by vLLM |
| FP8 KV cache for Hy4 | — | `FLASHMLA_SPARSE` (Hy4's backend) accepts `fp8_ds_mla` / `fp8` | `--kv-cache-dtype fp8` (a profile's `MODEL_VLLM_ARGS`) | Hy4's cache is BF16 today | About 1.75× the tokens (656 instead of 1152 bytes per latent token); slightly lossy |
| GPU memory utilisation above 0.90 | yes | yes | `--gpu-memory-utilization`; vLLM's own log advises leaving it unset with its extensible KV cache | all | GLM kept 12.9 GiB per GPU out of the cache, about +23% capacity if used |
| MTP speculative decoding (GLM has an MTP layer) | yes | — | `--speculative-config` (recipe: method mtp, 3-5 tokens) | GLM-5.3 | Faster decode per request, which is GLM's main cost; small extra KV and compute; unmeasured here |

HiSparse is the closest fit to the question. vLLM's own post on it ("GLM 5.3 Optimizations, Part 1: Hybrid HiSparse Offloading in vLLM", vllm.ai blog, September 2026) does this for GLM-5.3:

- it keeps only the top-k tokens the indexer selects on the GPU, and the rest of the sparse-MLA cache in host memory;
- it falls back to full GPU residency while there is room;
- it reports full 1M-token contexts on 8 × H200 and "substantially higher concurrency" than plain offloading. The text gives no numbers.

Its flags are for the commit it was benchmarked on. In v0.34 the host pool is `host_pool_gib` in the connector's `kv_connector_extra_config`, not in `--attention-config`. That is checked in `config/kv_transfer.py` of both images.

Effects on results:

| Route | Effect on the model's outputs |
|---|---|
| Native offloading, LMCache | none: the same cache bytes are moved, not changed |
| HiSparse | none by design (the model attends only to its top-k tokens anyway); unverified for us |
| FP8 cache for Hy4 | slightly lossy; DeepSeek-V3.2 ships with this format; unmeasured for Hy4 |
| MTP speculative decoding | none in distribution (rejection sampling keeps the sampling distribution) |
| Higher GPU utilisation | none |

## What this suggests (for the decision on part 3)

1. **GLM: native offloading** removes most of the 15% recompute and its slowing of other requests, for profile variables only. That is about a 15-20% shorter wait per session, not twice the agents. GLM's main cost is decode speed. MTP speculative decoding and fewer concurrent requests per GPU address that, not offloading.
2. **Hy4: an FP8 cache** (about 1.75× capacity: some 6 sessions at their peak instead of 3.6) is the cheapest step. **HiSparse** is the one route that could let it run 10 agents, because the GPU then holds only a hot buffer per request. It is experimental.
3. **DeepSeek and Qwen**: nothing to gain; nothing changes for them.

The smallest real test is one full B200 node with GLM-5.3: the same 20-agent single-idea setting as job 996751, with native offloading on. Compare recompute share, waiting time and per-request decode speed with 996751. Its design (profile variables, off by default) and submit line follow after the decision.

## Not verified

- No offloading configuration has been started. Startup checks of the routes on our models' code paths, including whether the indexer cache gets one copy or eight, need a full node for GLM; Hy4 is the same.
- The 992 GB peak RSS of GLM jobs is read as mostly mapped weights; that is inferred, not measured.
- The split of GLM's generation slowdown between batching and prefill interference is an estimate from the regression and the stats lines.

Sources: vLLM v0.34.0 and nightly 70b67cf8 source in the two images (`config/cache.py`, `config/vllm.py`, `config/kv_transfer.py`, `config/attention.py`, `distributed/kv_transfer/kv_connector/v1/offloading/`); [Inside vLLM's New KV Offloading Connector](https://vllm.ai/blog/kv-offloading-connector); [GLM 5.3 Optimizations, Part 1: Hybrid HiSparse Offloading in vLLM](https://vllm.ai/blog/2026-09-08-glm53-part1-hybrid-sparse-offloading); [DeepSeek-V3.2-Exp in vLLM](https://vllm.ai/blog/deepseek-v3-2).
