# The open-weight policy finder on DAIS: what was measured

What the setup in `infra/dais/` rests on, measured on DAIS (account `mpib_inst`) from 2026-11-27 to 2026-11-29. How to run it is in `infra/dais/README.md`. This report replaces the feasibility, sim-equivalence, network-check, Hy4, Kimi and shared-cache reports of those days (in git history before the slimming, tag `open-weights-2026-11-29`).

## The sims on CPUs

- The sim image (`algoinst.sif`, torch 1.11, a byte copy of Raven's) cannot use DAIS's H200 or B200 GPUs, but runs unchanged on the CPUs. The cheapest shape is single-threaded processes, one per hyperthread: 144,000 episodes (a little more than one real sweep) in 32 to 34 s on 36 hyperthreads of an H200 node, about 4,300 episodes per second, unchanged while vLLM served 20 sessions on its own cores (job 987890).
- A whole version from `sweep_config` to `scored` took about 80 s on a `small` node (48 cores); a real 256-point sweep about 20 s.
- **Slicing does not change results.** One config run whole, in halves and as one-point slices gives bitwise identical episodes (36,000 of 36,000); a 256-point sweep split into 32 and 16 parts gives identical scores. Seeding is per batch, so a slice replays exactly the games the whole sim gives it (`local_cluster.py` chooses only such splits).
- **CPU against Raven's A100:** the DAIS means of the `pf-20261104-1` final run at 24,000 episodes per point lie within 2 standard errors of all six Raven values (chi-squared 8.6 on 6 df). Shifts below about 1 pool point per point are not excluded.
- Single-threaded against 64 threads: identical in 35,999 of 36,000 episodes (one sampled decision differed through reduction order).

- The agent's image runs torch 2.5, the sims torch 1.11: two zero-shot rules of the DeepSeek rerun passed the agent's own `validate-rule` and failed in the sim image ("expected scalar type double but found float", and the reverse, on CPU as well). The acceptance check therefore validates in the sim image.

## The agents' network rule

- DAIS gives users no network namespace (`max_net_namespaces` = 0), so an agent's container shares the node's network.
- A seccomp allow-list (`noinet.py`: no socket but `AF_UNIX`, all 64 bits of the family compared, `io_uring_setup` refused) refuses `AF_INET`, `AF_INET6`, `AF_NETLINK`, `AF_PACKET` and the 64-bit bypass that defeated a first deny-list version; it is applied to every command the agent's shell runs (`agent_shell.sh`), while OpenCode keeps its connection to vLLM. It does not cover sockets a process already holds or receives, nor the host's abstract Unix sockets: a barrier against ordinary network use, with a transcript audit as the record (`agent_check.slurm.sh` checks it in the container).

## The models

| Model | Profile | Image | Layout | Ready after | Served context, KV cache |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 | `deepseek-v4.1-flash-1017` | vLLM v0.34.0 | TP 8, one B200 node | about 36 min cold | the profile's |
| GLM-5.3 | `glm-5.3` | vLLM v0.34.0 | TP 8, one B200 node | 1,771 s (weights 1,166 s) | 262,144; FP8 KV chosen by vLLM, 1,256,064 tokens |
| Hy4 (FP8) | `hy4-fp8` | nightly `70b67cf8` (no release serves it) | TP 8, one B200 node | 2,125 s (weights 1,776 s) | 294,912, output 65,536; BF16 KV, 504,256 tokens |
| Qwen3-Coder-Next | default | group image v0.25.1 | TP 2, 2 H200 | | 262,144; for debugging, not reported |
| Kimi K3.1 Pro | `kimi-k3.1-pro` | development build `kimi-k31-x86_64-cu135-7074371` | TP 8 x PP 2, two B200 nodes | | parked |

- **Hy4:** 4 agent slots. With 10 the server thrashed (4 requests running, 4 to 6 waiting, the cache 70 to 89 % full, no version done in 40 minutes, job 995756's first start); with 4 it runs at 260 to 300 tokens/s. Its first runs' failed attempts were all steps cut at a 32,768-token output limit of our own choice; the profile now allows 65,536, not yet run on a real server.
- **GLM-5.3:** reasoning effort is rendered into the system turn; the campaigns run at `high`, the model's default is `max`.
- **Kimi K3.1 Pro, parked:** it serves on two nodes with the build the recipe's two-node preset pins and passed its smoke and load stages, but the engine dies under real load with an index error in the model's state code (jobs 1000214 and 1000906; the second with prefix caching off). vLLM 0.34.0 cannot start its engine at TP 8 x PP 2 (job 999604: the KV block size its recurrent state forces cannot be split into the sparse-attention indexer's 64-token blocks). Retry when a released vLLM supports it.
- Every model runs at reasoning effort `high` (Levin, 2026-11-28); the job checks the rendered prompt for the effort's text before any agent starts.

## The shared start-up cache

The compile, Triton, FlashInfer and DeepGEMM caches depend on the image, the GPU type and the model, not on the project, so one folder per user, image and GPU type (`VLLM_CACHE_SHARED`) serves every project; off by default. vLLM v0.25.1 (Qwen) put the job's random API key into its compile cache's key, so no Qwen job reused another's graphs until the key moved into a mode-600 config file. Measured with Qwen on two H200 (jobs 1000261, 1000262): the start after the weights fell from 100 s to 36 s (torch.compile 42.9 s to 8.2 s, "Directly load the compiled graph(s) … from the cache"), the answer identical. A published seed (`VLLM_CACHE_SEED`) is fetched into an empty folder before the server starts. Not verified: FlashInfer's file locks across nodes on GPFS, and the warm start of the v0.34 models.

Harness opencode runs only here, against the job's own model server: the path through OpenRouter and a second container spawner on the proxy host was removed with the slimming.

## DAIS facts

- Partitions: `gpu` holds whole nodes (`--qos=g0008 --gres=gpu:8`), `gpu1` is shared (at most 12 cores and 250 GB per GPU), `gpudev` 15 minutes and one job per user, `small` CPU only (at most 64 cores, 750,000 MB; `--mem` required).
- A job gets none of the submitting shell's variables (`SBATCH_EXPORT`): name each in `--export`.
- Scratch: 8 TB and 8M files; no backup; GPFS's `du` shows about twice the apparent size; from 2027-02-01 files not accessed for 12 weeks are deleted.
