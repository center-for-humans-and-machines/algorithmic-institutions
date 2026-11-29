# One vLLM start-up cache across projects on DAIS

Study of 2026-11-29 for Levin's question: can the model server's start-up caches live in one place shared across projects, and perhaps across users of the `mpib` group, instead of in each project's `$PF_SCRATCH/cache`? His assumption is that these caches depend on the image, the model and the GPU, not on the project.

**Answer.** Mostly yes, with one exception that matters today. The caches are keyed by library version, GPU architecture and kernel or model content, not by project. But vLLM v0.25.1, the group image that Qwen runs on, puts the job's random API key and its home folder into the key of its compile cache. So no Qwen job has ever reused another's compiled graphs, even within one project. That version also writes the key, in plain text, into the cache.

Recommendation, at a glance:

- one cache per user, per image and per GPU type, shared by all of that user's projects;
- opt-in through a single variable, `VLLM_CACHE_SHARED`;
- the key passed to vLLM in a mode-600 file instead of the environment;
- no group-writable folder.

Its test on `gpudev` is under "Test" below.

## 1. Inventory

What the jobs bind today (`infra/dais/common.sh`, `vllm_container`):

- `$PF_SCRATCH/cache`, read-write, as:
  - `XDG_CACHE_HOME`
  - `VLLM_CACHE_ROOT=…/vllm`
  - `TRITON_CACHE_DIR=…/triton`
  - `FLASHINFER_WORKSPACE_BASE`
- the job's own home, `$PF_RUN/home`, new for every job;
- Kimi's profile adds `HF_MODULES_CACHE` and `TIKTOKEN_CACHE_DIR` under the same folder.

Measured on the real caches (read only) of `policy-finder-{agents,glm,hy4,kimi,pipe,single}`:

| Cache (path under the cache folder) | Size after real runs | What is in it | Keyed on (from paths, key files and code in the images) | Absolute paths or run data inside |
|---|---|---|---|---|
| torch.compile, `vllm/torch_compile_cache/<hash>/rank_<i>_<j>/` and `torch_aot_compile/<sha256>` | 12 GB in agents (15 dirs), 5.9 GB pipe, 0.9 GB single; none for GLM, Hy4, Kimi | compiled graph artifacts, Inductor code, `cache_key_factors.json` | a hash of the vLLM code, the compiler (torch/Inductor) version, the model and parallel config (TP layout per rank), and the env factors: every `VLLM_*` variable not ignored | in v0.25.1 the env factors hold **`VLLM_API_KEY` in plain text** and `VLLM_CONFIG_ROOT` (the run's home); 30 + 14 + 2 files hold a key. v0.34.0 ignores both |
| Triton, `triton/<hash>/` | 50–430 MB, 1,200–7,300 files | `.cubin`, `.ptx`, LLVM IR, `kernel.json`, `__grp__*.json` | kernel source, options, GPU target, Triton version (3.6 in v0.25.1, 3.8 in v0.34) | the group files list their children by **absolute path**: an entry copied to another path misses (safely: Triton checks the files exist) |
| FlashInfer JIT, `.cache/flashinfer/<version>/<sm>/` | 36–103 MB | generated and compiled kernels, `.lock` files, a JIT log | FlashInfer version, GPU architecture (`90a` H200, `100a` B200, `120f` RTX Pro) | log only |
| FlashInfer autotuning, `vllm/flashinfer_autotune_cache/<version>/<sm>/<hash>` | 0.3–1.3 MB | the chosen kernel configurations, with CUDA, cuBLAS, cuDNN and CUTLASS versions | version, architecture, a hash of the problem | none. **Slot for the Kimi engineer's answer** on where its long autotuning (about two hours by the recipe) stores results and whether they are reused |
| DeepGEMM, `vllm/deep_gemm/cache/<kernel>.<hash>` | 8–35 MB | JIT-compiled GEMM kernels and `meta.json` | kernel name, `sm100`, shape hash | `meta.json` records its build's temporary path (not used to load) |
| Model info, `vllm/modelinfos/` | kB | a model class's capabilities | module name, code hash | none |
| TileLang, **in the job's home** `~/.tilelang/cache/<version>/<platform>/kernels/<hash>` | 16 MB per DeepSeek job, then thrown away | `.cu`, `executable.so`, `params.pkl` | TileLang version, platform, kernel hash | lost with the run folder: DeepSeek recompiles about 140 TileLang kernels at every start |
| CUDA JIT, `~/.nv/ComputeCache` (home) | empty | — | — | — |
| HF modules, tiktoken (Kimi profile) | 0.5 MB, 22 MB | the model's remote code, the tokenizer vocabulary | model revision, file hash | none |
| `~/.config/vllm/usage_stats.json` (home) | kB | hardware and config description for vLLM usage statistics (not sent: offline) | — | not a cache |

Start-up time saved by a warm cache, measured from the log line "Loading weights took" to the API server's "Available routes" line, both by `vllm.log`'s own timestamps. That span covers memory profiling, compilation, KV-cache allocation, CUDA graphs, autotuning and warm-up, so it is shorter than the profiles' "ready minus loading" (for GLM 993477: 1,771 − 1,166 = 605 s, which also counts the start before loading). Weight loading itself is not cached here: it depends on the node's page cache, 87 s on a node that had read GLM before against 1,180 s on one that had not.

The table is indicative only. There is one cold job per model, and nodes and dates were not controlled. Hy4's two "cold" jobs ran one after the other, so its 120 s gain may not come from the cache.

| Model, image | Cold cache (first job) | Warm cache (later jobs, same folder) | Saved per job | Notes |
|---|---|---|---|---|
| GLM-5.3, v0.34.0, 8 B200 | 496 s (993477) | 84–92 s (994876, 995665, 996751) | about 400 s | JIT warm-up 5.9 s, then 0.7 s; FlashInfer autotune "config cache hit" |
| DeepSeek-V4.1-Flash, v0.34.0, 8 B200 | 1,189 s (993428) | 260–272 s (994602, 994603, 995532, 995666) | about 920 s | still about 140 TileLang compiles per start (home cache lost); their share of the 260 s is not in the logs |
| Hy4, nightly, 8 B200 | 249–251 s (993531, 995184) | 127–131 s (995576, 995756, 996790) | about 120 s | `torch.compile` off for this model; a 63–65 s JIT warm-up repeats at every start |
| Qwen3-Coder-Next, v0.25.1, 2 GPUs | — | 59–127 s, no trend | 0 today | `torch.compile took 27 s` at every start: never reused (the key in the hash) |
| Kimi K3.1 Pro, v0.34.0 | too few runs | — | — | — |

## 2. Is a cache independent of the project?

Yes for every entry, with three caveats.

- **v0.25.1's compile cache.** Its key includes the job's API key and home path, so two projects never produce the same entries, and neither do two jobs. Every Qwen start since 27 November wrote 680–770 MB of compiled graphs that no later job could use: 18.8 GB in all in agents, pipe and single. With a constant key environment, as in the design below, the entries depend only on image, model config, TP layout and GPU.
- **Triton's absolute paths.** An entry hits only at the path it was written at. A fixed path inside the container (`/vllm-cache`) makes that the same for every project and every user.
- **The DeepSeek TileLang cache** is in the job's home today, so it is per job, not per project.

Nothing in the caches is project content: no prompts, no agent output, no port or run-folder path in any key. Only v0.25.1's key files hold a secret, and only of finished jobs, whose servers listened on 127.0.0.1 and are gone. They should still be deleted (below).

## 3. Safety of sharing

| Risk | Assessment |
|---|---|
| Two jobs writing at once | Triton writes to a temporary folder and renames it; FlashInfer JIT takes file locks (`.lock` seen); DeepGEMM builds under `deep_gemm/tmp/` and renames. Within a project the cache has been shared by concurrent jobs since 27 November (several full-node and gpudev jobs at once), and no start failure in the logs points to it. vLLM v0.34's compile cache saves through `write_atomic` (`compilation/compiler_interface.py`). v0.25.1's compile cache is a new case: until now every Qwen job had a compile folder of its own (the key was in its hash), so two cold jobs writing the same `torch_compile_cache/<hash>/rank_i_j` at once has never happened and is unproven. Warm the cache with one job before several start together; the seed fetch below makes most starts warm |
| A job killed mid-write | renames leave either the old state or the new one; a temporary folder may stay behind (harmless, prunable) |
| Two images or vLLM versions in one folder | keys include versions, and the agents folder has held v0.25.1, v0.34.0 and the nightly side by side without collisions. The design still separates images, so that one image's cache can be deleted without touching another's |
| Different GPU types | FlashInfer, Triton and DeepGEMM key on the architecture; vLLM's compile key does not show the GPU explicitly (inferred). The design separates by compute capability (`sm90` H200, `sm100` B200) |
| Two-node jobs | both nodes bind the same folder; renames are atomic on GPFS; FlashInfer's `flock` across nodes on GPFS is not verified |
| Across users | compiled kernels are executable code, and TileLang's `params.pkl` and Inductor's artifacts are loaded with pickle: a writable shared folder lets any writer run code in every reader's job, with the reader's account, its scratch and its secrets. A group-writable cache is therefore not recommended. Reading another user's cache is as much trust as using their image: only from a person you would take an image from |

## 4. Design options

| Option | What it is | For | Against |
|---|---|---|---|
| **(a) one cache per user, per image and GPU** (recommended) | `VLLM_CACHE_SHARED=/dais/fs/scratch/$USER/vllm-cache` → `<that>/<image tag>/sm<cap>/`, bound at `/vllm-cache` | every project of a user warms once; no group write; one variable | the first job after switching is cold once |
| (b) a published read-only seed for other users | the owner copies a warm `<tag>/sm<cap>/` to a group-readable folder, listed in the shared-assets table of ml-knowledge-base (#6). A new user's first job copies it into their own (a) folder: `cp -a`, seconds to a minute for 1–2 GB | others skip the cold start, and nobody writes into anyone's folder | a copy, not a live share; trust as for an image. Hard links need the same file system and owner rights, and an overlay mount needs a writable upper layer per job, so plain copying is simpler |
| (c) group-writable shared folder | one folder for everyone | simplest | code from any writer runs in every job (above): no |
| (d) leave as is, fix only the key | pass the key in a file in every job | removes the secret and makes Qwen's compile cache reusable within a project | each project still compiles once |

What (a) and (b) change, on branch `policy-finder-shared-vllm-cache` (reviewed, merged into `policy-finder-open-weights`; off unless `VLLM_CACHE_SHARED` is set):

- **`common.sh`:**
  - **Folder:** with `VLLM_CACHE_SHARED` set, the cache folder is `<dir>/<EXPECT_VLLM_TAG as a file name>/sm<compute capability from nvidia-smi>`, bound at `/vllm-cache`.
  - **Extra caches:** `TILELANG_CACHE_DIR` and `CUDA_CACHE_PATH` go there too; `VLLM_CONFIG_ROOT` is constant and `VLLM_NO_USAGE_STATS=1`.
  - **Refusals** (`check_vllm_cache`):
    - an unknown GPU type;
    - a path that is relative or contains `:`;
    - a job umask that lets group or others write;
    - any of the three folder levels not owned by the user, not writable, or writable by others.
  - **Job log:** names the folder ("vLLM cache: …").
- **The key:**
  - **Images that hash it into the compile key** (vLLM before v0.34, i.e. the group's v0.25.1): the key reaches vLLM through `--config <home>/.vllm_serve.yaml` (mode 600, quoted value).
    - That version logs it in its "non-default args" line, so its `vllm.log` is created mode 600.
    - The scripts print server logs through `log_tail`, which drops that line.
  - **v0.34 and later**, which ignore the key in the compile key: it stays in the environment, as without a shared cache.
  - A test checks, on both paths, that the key is in no file a job writes except `api_key`, `auth_header` and the config file, all mode 600.
- **Kimi:** its profile puts `HF_MODULES_CACHE` and `TIKTOKEN_CACHE_DIR` under `$PF_SCRATCH/cache`.
  - That folder is not bound in shared mode, and the profile is sourced before the shared folder is known.
  - So `common.sh` rewrites `$PF_SCRATCH/cache` to the bound path inside `MODEL_VLLM_ENV` after defaulting it. Unset, that is the identity.
  - `load_check.slurm.sh` creates and checks the right folder.
- **The seed (option b):**
  - **When:** `fetch_vllm_cache` runs once per job on the head, before the server starts, only with `VLLM_CACHE_SHARED` set and outside dry runs.
  - **What:** `timeout 600 rsync -rlt --safe-links --ignore-existing --chmod=go-w` from `VLLM_CACHE_SEED/<tag>/sm<cap>`. The default seed is `/dais/fs/scratch/levinb/vllm-cache-seed`; empty turns the fetch off.
  - **Never fatal.**
  - **Skipped when:** the seed is the user's own folder, it is missing or unreadable, it has files others can write (refused), or another job holds the `mkdir` lock (5 minutes, stale after 15).
  - **Never:** `--delete`, `--inplace` or `--partial`.
- **Why the seed is a snapshot, not the owner's live cache:**
  - Not every library writes its files under a temporary name and renames them.
  - Triton (`os.replace`), TileLang (`os.replace`), DeepGEMM (a temporary folder) and vLLM v0.34's compile cache (`write_atomic`) do.
  - FlashInfer's JIT build writes its outputs in place under its lock, and its autotune file and v0.25.1's compile cache were not checked.
  - A reader copying the live folder could therefore copy a file a running job is writing, and `--ignore-existing` would keep the torn file for good.
  - So `publish_vllm_cache.sh <live folder>` copies the live folder to `<seed>/<tag>/sm<cap>.new.<pid>` and renames it into place. A fetch sees the old snapshot, the new one, or (between the two renames) none, and then skips.
  - Publish when no job is using the live folder. That is why the default seed is `vllm-cache-seed`, not the owner's `vllm-cache`.
- **Modes in the seed:** some libraries write cache files mode 600. Examples are FlashInfer's autotune configs (`vllm/flashinfer_autotune_cache/.../autotune_configs_dp0_rank*.json`) and vLLM's `vllm/modelinfos/*.json`, both found in DeepSeek's v0.34 cache of job 1000562; CUDA's `nv_compute` folder is 700.
  - The publish copy therefore uses `--chmod=u+rwX,go+rX,go-w`, and the script fails loudly if anything in the seed is still not readable by others (`find <seed> ! -perm -004`).
  - The fetch keeps `--chmod=go-w`. Without `-p`, rsync gives a new file the seed file's mode masked by the fetching job's umask. A file that is 644 in the seed therefore arrives 644 (or 600 under a stricter umask), and it is always readable by its new owner.
- **A symlink into the image:** FlashInfer leaves one symlink that points into the image. `--safe-links` skips it on publish and fetch, and FlashInfer recreates it when it is missing.
- **Reading the seed** needs group read and execute on the path. Levin's scratch folder is `drwxr-x---` with an ACL; whether other users can reach it is not checked.
- **Unset (the default):** the command line is byte for byte what it was. Six cases were compared by the review, and the fixture test passes on DAIS bash 4.4, so a resumed job finds its old cache.
- **Stale or corrupt entries:** a new image tag or GPU type gets a fresh folder by construction; a suspected bad entry is handled by renaming `<tag>/sm<cap>`, and the next job rebuilds it, fetching the seed first.
- **Clean-up done** (Levin's approval): the never-reused v0.25.1 compile entries were deleted.
  - `pipe` 5,977 MB, `single` 883 MB, `policy-finder` 1,353 MB.
  - `agents` (about 12 GB) follows when the Hy4 jobs using that folder have ended.

## Test

Two `gpudev` jobs, run one after the other on the same node (daisg104, 2 × H200, `sm90`), with Qwen3-Coder-Next on the group image v0.25.1:

- both used the branch's `common.sh` with `VLLM_CACHE_SHARED=/dais/fs/scratch/levinb/vcache-test/shared`;
- each had a PF_SCRATCH of its own (`projA`, `projB`);
- the shared folder started empty;
- each asked one temperature-0 question with seed 1.

| | Job 1000261, projA, cold | Job 1000262, projB, warm |
|---|---|---|
| Cache folder | `shared/vllm_vllm-openai_v0.25.1/sm90`, empty | the same, 1,367 files |
| Start to ready | 397 s | 196 s |
| Loading weights (page cache, not ours) | 156 s | 52 s |
| Weights loaded to ready | 100 s | 36 s |
| torch.compile | 42.9 s (compiled, AOT saved) | 8.2 s ("Directly load the compiled graph(s) … from the cache", AOT loaded) |
| CUDA graph capture | 26 s | 16 s |
| Compile cache directory | `e3c4c409fc` | `e3c4c409fc`, the same: the key no longer depends on the job |
| Answer (sha256 of the text) | `c170bc77…`, 309 bytes | `c170bc77…`, identical |
| Cache files after the job | 1,367 (815 MB) | 1,367: nothing new written |
| Files in the cache containing the job's key | 0 | 0 |

The second project reused everything the first compiled. On this model, the start after weights fell from 100 s to 36 s. The weight loading also differs between the jobs, but that is the node's page cache (the same node twice), not this design.

## Not verified

- Whether FlashInfer's file locks hold across two nodes on GPFS.
- Two cold jobs writing v0.25.1's compile cache at once (above).
- The fetch and the publication with real users: tested with files in the test suite only.
- The share of DeepSeek's 260 s warm start that TileLang takes; it is not in the logs.
- The design's effect on v0.34 models, which already ignore the key: there it moves the cache and adds TileLang. That was tested only through the dry-run command line, not with a server.
