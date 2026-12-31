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
| `restructure` merged into `main` (PR #264) | | | merged by Levin on 2026-12-31 (merge commit `8d25059b`); the handover work continues on the branch `handover` |

## Step 2 (cross-model round)

Submitted 2026-12-25 from commit `0414d8d6` (head of #264), 24 h limit, one node each.
One-change: `PF_CHAINS=10,PF_CHANGES=10`, 20 slots. Zero-shot: `PF_CHAINS=20`, 40 slots.
Re-evaluation jobs (`--slices` 15 for exp2, 45 for exp1, seed 100000) wait with
`--dependency=afterany` on their campaign job. A campaign job cut by its limit is
resubmitted unchanged, and its re-evaluation jobs submitted again after it.

| Model | Mode | Campaign job | Run folder | Re-evaluation (exp2, exp1) | State |
|---|---|---|---|---|---|
| DeepSeek | one-change | 1188305 | dsv41-oc10x10-2026-12-25 | 1188306, 1188307 | done in 6 h 4 min, 110 of 110 versions per experiment; re-evaluated |
| DeepSeek | zero-shot | 1188308 | dsv41-zs20-2026-12-25 | 1188309, 1188310 | done in 1 h 19 min, 20 of 20 scored per experiment; re-evaluated best rule: exp2 67.75 (se 0.28), exp1 648.04 (se 0.20) |
| GLM-5.3 | one-change | 1188311 | glm53-oc10x10-2026-12-25 | 1188312, 1188313 | campaign done in 8 h 12 min, 110 of 110 versions per experiment, 7 agent runs at the time limit; re-evaluated |
| GLM-5.3 | zero-shot | 1188314 | glm53-zs20-2026-12-25 | 1188315, 1188316 | done in 4 h 23 min, but not used: with 40 sessions at once the server was too slow, 68 of 103 agent runs ended at the 80-minute limit, and 4 of 40 rules failed after three attempts (36 scored). Rerun below |
| GLM-5.3 | zero-shot, rerun with 20 slots (`RUN_TAG=s20`) | 1192006 | glm53-zs20-s20-2026-12-25 | 1192007, 1192008 | campaign done in 2 h 56 min, 20 of 20 scored per experiment, 4 agent runs at the time limit; re-evaluated |
| Mistral | one-change | 1188317 | mistral5-oc10x10-2026-12-25 | 1188318, 1188319 | done in 1 h 44 min, 110 of 110 versions finished per experiment; re-evaluated |
| Mistral | zero-shot | 1188320 | mistral5-zs20-2026-12-25 | 1188321, 1188322 | done in 1 h 16 min, 20 of 20 scored per experiment; re-evaluated |

Step 2 finished 2026-12-26. Re-evaluated scores ( the last version of each chain, and all zero-shot rules):

| Model | exp2 one-change, median (min to max) | exp1 one-change | exp2 zero-shot | exp1 zero-shot |
|---|---|---|---|---|
| DeepSeek | 64.46 (60.87 to 69.45) | 649.42 (634.59 to 651.47) | 61.49 (59.93 to 67.75) | 638.37 (588.21 to 648.85) |
| Mistral | 65.19 (61.91 to 70.59) | 648.35 (629.43 to 651.80) | 62.69 (60.30 to 66.36) | 641.80 (588.21 to 649.04) |
| GLM-5.3 (zero-shot: the rerun) | 69.05 (60.51 to 72.01) | 649.61 (646.99 to 653.32) | 62.50 (59.62 to 66.31) | 642.81 (598.38 to 649.95) |

Hy4 takes Mistral's place only if Mistral's campaigns fail on the model server and 12 hours
of debugging do not fix it.

## Step 3 (extended run)

**Model: GLM-5.3** (decided 2026-12-26 by the rule of the plan). In exp2 one-change its
chains end clearly higher: 7 of 10 at 67.9 or above, against 1 of 10 for DeepSeek and 2 of
10 for Mistral (last versions, sorted: GLM 60.5 63.9 67.3 67.9 68.2 69.9 70.2 70.3 71.8
72.0; DeepSeek 60.9 62.0 62.4 64.2 64.2 64.8 66.0 66.3 66.5 69.4; Mistral 61.9 62.5 62.8
63.2 64.9 65.5 65.9 66.3 68.9 70.6). In exp1 and in zero-shot the three models are level.
Caveat: in November DeepSeek at 20 changes reached the level GLM had at 10 (recorded
scores), so the gap may close with more changes.

Submitted 2026-12-26 from commit `0414d8d6`, `RUN_TAG=ext`, 20 slots per job (GLM-5.3
is too slow with 40 sessions), so the one-change run is one job per experiment with stages
files `$S/stages/one-change-exp{2,1}.txt`. A job cut at 24 h is resubmitted unchanged and
its re-evaluation submitted again.

| Run | Campaign job | Run folder | Re-evaluation | State |
|---|---|---|---|---|
| One-change exp2, 20 x 20 | 1194509 | glm53-ext-oc20x20-exp2-2026-12-26 | 1194510 | done in 14 h 54 min, 420 of 420 versions scored; re-evaluated |
| One-change exp1, 20 x 20 | 1194511 | glm53-ext-oc20x20-exp1-2026-12-26 | 1194512 | running since 03:18 on 2026-12-26; 19 chains done, chain 5 at version 8 of 21 (see below) |
| Zero-shot, 20 rules per experiment | 1194513 | glm53-ext-zs20-2026-12-26 | 1194514 (exp2), 1194515 (exp1) | done in 2 h 38 min, 20 of 20 scored per experiment; re-evaluated |

Chain 5 of exp1 (`pfoc-exp1-glm53-high-ext-5`) is slow by the agent's own doing: since
version 4 its agent fits a response model of its own and runs long simulations with it, and
nearly every run ends at the 80-minute limit (three attempts per version, so about 4 hours
each; versions 4 to 6 failed, version 7 scored). The server is not the cause (it is nearly
idle). Plan: the job runs to its 24 h limit, the re-evaluation then runs on what exists, the
job is resubmitted for the rest of chain 5, and the re-evaluation is run again at the end.

Job 1194511 was cut at its 24 h limit (2026-12-27 03:14) with chain 5 on version 9; it was
resubmitted as 1202267, with re-evaluation 1202268 after it. Job 1202267 was cut in turn
(2026-12-28 03:11) with chain 5 on version 15 (versions 8 to 14 all failed at the time limit);
the ssh connection was closed from 2026-12-27 evening to 2026-12-31, so it was resubmitted
only on 2026-12-31 as 1252223, with re-evaluation 1252224 after it.

**Chain 5 cut (decided 2026-12-31, Levin; final after two reversals the same day):** the
resubmitted jobs (1252223/1252224, then 1252392/1252394) were cancelled, the last one after
38 minutes in version 15. The chain ends with version 7 as its best rule (646.99
re-evaluated): versions 4 to 6 and 8 to 14 failed at the agent time limit, version 15 was
cut, versions 16 to 21 never started; the re-evaluation lists 15 to 21 as "no final" like
the failed ones. Reasons: its value can only rise, so stopping is conservative; the winner
cannot plausibly change; experiment 1 is Supplementary Information only; the incident is
documented by 11 versions. Reported as: one of the 20 chains was stopped after version 14,
after seven consecutive versions without a submitted rule, and is counted with its best rule
so far (a post-hoc stop, stated as such). **Step 3 is finished**; the table below is final
(exp1 re-evaluation 1202268). Interim re-evaluation (1194512;
19 chains of exp1 complete, chain 5 up to version 7):

| Run | Selected rule, re-evaluated (se) | Chains at the last version: median (min to max) | Median chain after 5, 10, 15 changes |
|---|---|---|---|
| exp2 one-change | 73.05 (0.29), `pfoc-exp2-glm53-high-ext-1-v19` | 70.33 (64.29 to 73.05) | 66.39, 67.92, 69.76 |
| exp1 one-change (chain 5 stopped after version 14) | 653.87 (0.19), `pfoc-exp1-glm53-high-ext-20-v20` | 650.05 (637.95 to 653.87) | 648.87, 649.20, 650.06 |
| exp2 zero-shot | 69.57 (0.28) | 63.66 (60.19 to 69.57) over 20 rules | |
| exp1 zero-shot | 646.81 (0.21) | 637.55 (588.21 to 647.76) over 20 rules | |

References on the same seeds: exp2 zero 60.62, `ah` 56.37, `levin_sigmoid` 69.42,
`pf-20261008-3-v6` 72.32; exp1 zero 588.21, humanlike 548.62.
