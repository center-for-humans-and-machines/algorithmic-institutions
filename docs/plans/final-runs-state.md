# Final runs: state

Kept by the orchestrating session; newest facts replace older ones. Design and decision
rule: `docs/plans/repo-restructure.md`, "The final runs".

- DAIS checkout: `/dais/u/levinb/algorithmic-institutions-restructure`; scratch
  `/dais/fs/scratch/levinb/policy-finder-agents` (run folders in `run_folders/`, logs in `logs/`).
- Nodes that fail job launches, excluded with `-x`: daisg205, daisg207, daisg210.
- A GPU job: `-p gpu --qos=g0008 --gres=gpu:b200:8 --exclusive --mem=0 -c 96`, with
  `VLLM_CACHE_SHARED=/dais/fs/scratch/levinb/vllm-cache`, `REASONING_EFFORT=high`.

## Step 1 (gates)

| Gate | Job | Run folder | State |
|---|---|---|---|
| DeepSeek smoke | 1182503 | dsv41-smoke-2026-12-25 | passed |
| Mistral smoke | 1182504 | mistral5-smoke-2026-12-24b | passed |
| Prompt check | | | identical (commit 50e2ce58) |
| Resume stage, DeepSeek | 1187096 | dsv41-resume-2026-12-25 | passed: killed after 171 s, resumed, 6 of 6 versions scored (the 2 killed agent runs counted as lost and rerun) |
| GLM-5.3 smoke | 1187298 | glm53-smoke-2026-12-25 | passed: 16 of 16 versions scored, 963 requests finished `stop`, none `error` |
| Mistral load test (40 sessions; stages file `$S/stages/load40.txt`) | 1187299 | mistral5-load40-2026-12-25 | passed: 20 of 20 agent versions scored per experiment, up to 34 requests running at once, 1,623 requests finished `stop`, none `error`; agent runs 161 to 375 s |
| Re-evaluation of the DeepSeek smoke run | 1187300, 1187301 | dsv41-smoke-2026-12-25/reevaluate | passed (summaries and reference scores written) |
| Agent check after its trim (Mistral, 4 B200, `WITH_MODEL=1`), not a gate | 1187532 | | passed, 0 failures |
| `restructure` merged into `main` (PR #264) | | | merged 2026-12-25, all gates passed |

## Step 2 (cross-model round)

Not submitted. Models: DeepSeek, GLM-5.3, Mistral; Hy4 in place of Mistral if the load test
fails and 12 hours of debugging do not fix it. Two jobs per model with a run folder each
(one-change `PF_CHAINS=10,PF_CHANGES=10`, 20 slots; zero-shot `PF_CHAINS=20`, 40 slots),
from `main` after the merge; re-evaluation jobs chained with `--dependency=afterany`.

## Step 3 (extended run)

Not submitted. DeepSeek unless another model is clearly superior in step 2; 20 x 20 and
20 zero-shot rules per experiment, its own `RUN_TAG` and run folders.
