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
| Resume stage, DeepSeek | 1187096 | dsv41-resume-2026-12-25 | running |
| GLM-5.3 smoke | 1187298 | glm53-smoke-2026-12-25 | running |
| Mistral load test (40 sessions; stages file `$S/stages/load40.txt`) | 1187299 | mistral5-load40-2026-12-25 | running |
| Re-evaluation of the DeepSeek smoke run | 1187300, 1187301 | dsv41-smoke-2026-12-25/reevaluate | completed, output not yet read |
| `restructure` merged into `main` (PR #264) | | | open |

## Step 2 (cross-model round)

Not submitted.

## Step 3 (extended run)

Not submitted.
