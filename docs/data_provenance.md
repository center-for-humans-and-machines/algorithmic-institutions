# Data provenance

What the policy finder's results rest on: the run folders of the final runs, the earlier
proprietary-model runs, the human data and the models the simulations read. Checked on
2026-12-31 against DAIS (`ssh dais`) and S3; what could not be checked is marked.

**Locations.** A run folder `<run>` is on DAIS at
`/dais/fs/scratch/levinb/policy-finder-agents/run_folders/<run>/` and on S3 at
`s3://chm-algorithmic-institutions/policy_finder/runs/<run>/` (endpoint
`https://objectstore.hpccloud.mpcdf.mpg.de`). Job logs are in
`/dais/fs/scratch/levinb/policy-finder-agents/logs/<job name>.<job id>.out`. The layout of a
run folder: `scripts/policy_finder/run_store.py` and the README at
`s3://chm-algorithmic-institutions/policy_finder/runs/README.md`.

**What S3 holds of a run.** `run_store.sync` uploads `manifest.json`, `code/`, the version
folders `chains/<chain>/versions/` with `chains/<chain>/index.json`, and `campaign/`, when a
version is scored and when the campaign ends. It does not upload `reevaluate/` (the
re-evaluations; added by hand, next paragraph), `worktrees/`, `agent_runs/`, `local_cluster/` or `exports/`, nor the sims'
per-round `*.parquet` (not recorded). So the S3 copy is
a fraction of the DAIS folder. The re-evaluations' result files were added to S3 by hand on
2026-12-31 with `aws s3 sync`, under `<run>/reevaluate/<campaign>/` for the nine campaign
run folders of the two tables below and the RL reference: the `*.tsv` and `*.json` files at
the top of each re-evaluation (lineages, versions, references, curve, slices, summary,
resume; 7 objects per campaign), which is all the result units in `results/` read. The
per-slice simulation folders stay on DAIS only (0.2 to 1.6 GB per run), except the RL
reference's per-slice `score.json`. **Complete** below means: every DAIS file of the synced part
is on S3 under the same key with the same size (listings of 2026-12-31, 983,815 DAIS files
and 217,851 S3 objects); for the two extended one-change runs, the MD5 of every version's
`manifest.json`, `state.json`, `instance.json` and every chain's `index.json` (2,541
files) also equals the S3 ETag. Contents of other files were compared by size only. In every
run the campaign log on DAIS is about 120 bytes longer than on S3: the line
"uploaded the run to ..." is written after the upload; nothing else differs unless stated.

**Common settings.** Every run of 2026-12-25 and 2026-12-26 except the gates ran from commit
`0414d8d6` (`0414d8d6d57aeb17d6bfe6585f3449443e939d86`, the head of pull request #264;
`manifest.json` `commit`, `clean: true`), reasoning effort `high`, the sim image
`algoinst.sif` (sha256 `fe358c02...`) and the agent image (sha256 `4d3ba8cc...`), as
recorded in each `manifest.json`. Re-evaluations (`infra/dais/reevaluate.py`): seed 100000,
slices of 2000 episodes at seeds 100000 + 2j, 15 slices in experiment 2 (30,000 episodes per
version), 45 in experiment 1 (90,000), code of the run (`code: null`; `resume.json`),
references from `infra/dais/references/exp{1,2}.yml`. Models (`manifest.json`):
DeepSeek-V4.1 = `deepseek-ai/DeepSeek-V4.1-Flash-1017`, GLM-5.3 = `zai-org/GLM-5.3`,
Mistral-5-flash = `mistralai/NemoChonk-Flash-422B-A24B-Preview`. One-change runs are
`single_idea` campaigns (n chains x n changes), zero-shot runs `free` campaigns of 20 rules.

## 1. The three-model round of 2026-12-25

| run folder | what | model, settings | campaign job; re-evaluation jobs (exp2, exp1) | re-evaluation | S3 size | S3 copy |
|---|---|---|---|---|---|---|
| `dsv41-oc10x10-2026-12-25` | one-change, both experiments | DeepSeek-V4.1, 10 x 10, 10 slots | 1188305; 1188306, 1188307 | 110 versions per experiment; selected exp2 69.45, exp1 651.47 | 579 MB, 21,707 objects | complete |
| `dsv41-zs20-2026-12-25` | zero-shot, both experiments | DeepSeek-V4.1, 20 rules, 20 slots | 1188308; 1188309, 1188310 | 20 rules each; best exp2 67.75, exp1 648.04 | 253 MB, 4,303 objects | complete |
| `glm53-oc10x10-2026-12-25` | one-change | GLM-5.3, 10 x 10 | 1188311; 1188312, 1188313 | selected exp2 72.01, exp1 653.32 | 1.61 GB, 22,173 objects | complete |
| `glm53-zs20-s20-2026-12-25` | zero-shot, rerun with 20 slots | GLM-5.3, 20 rules | 1192006; 1192007, 1192008 | best exp2 66.31, exp1 649.95 | 358 MB, 4,522 objects | complete |
| `mistral5-oc10x10-2026-12-25` | one-change | Mistral-5-flash, 10 x 10 | 1188317; 1188318, 1188319 | selected exp2 70.59, exp1 651.78 | 8.70 GB, 16,499 objects | complete |
| `mistral5-zs20-2026-12-25` | zero-shot | Mistral-5-flash, 20 rules | 1188320; 1188321, 1188322 | best exp2 66.36, exp1 648.29 | 278 MB, 4,109 objects | complete |
| `glm53-zs20-2026-12-25` | zero-shot, **superseded** by the s20 rerun (40 slots: 4 of 40 rules failed, 36 scored) | GLM-5.3, 20 rules, 40 slots | 1188314; 1188315, 1188316 | exp2 3 rules without a final, exp1 1 | 234 MB, 4,578 objects | complete |

Jobs 2026-12-25 to 2026-12-26, all `COMPLETED` (`sacct`). Commit `0414d8d6`. Selected/best scores:
the re-evaluation's `summary.json` `selected`. Sizes on DAIS: 24.5 GB, 134,996 files (dsv41-oc10x10) down to 4.0 GB, 40,888 files (dsv41-zs20).

### The gates before it (not results)

| run folder | what | jobs | commit | S3 |
|---|---|---|---|---|
| `dsv41-smoke-2026-12-25` | DeepSeek smoke, all four campaign kinds, 2 x 2; re-evaluated at 2 slices of 20 episodes | 1182503; 1187300, 1187301 | `305e7962` | 93 MB, 2,139 objects, complete |
| `dsv41-resume-2026-12-25` | resume after a kill, DeepSeek | 1187096 | `50e2ce58` | 80 MB, 1,836 objects, complete |
| `glm53-smoke-2026-12-25` | GLM-5.3 smoke | 1187298 | `50e2ce58` | 104 MB, 2,177 objects, complete |
| `mistral5-smoke-2026-12-24b` | Mistral smoke | 1182504 | `2eb6accc` | 93 MB, 2,064 objects, complete |
| `mistral5-load40-2026-12-25` | Mistral load test, 40 sessions, 20 x 1 per experiment | 1187299 | `50e2ce58` | 149 MB, 3,264 objects, complete |
| `dsv41-smoke-2026-12-24` | **superseded** DeepSeek smoke (job cancelled) | 1181769 (`CANCELLED`) | `9de82308` | not on S3 (DAIS only, 0.5 GB, 6,919 files) |
| `mistral5-smoke-2026-12-24` | **superseded** Mistral smoke (jobs failed) | 1182313, 1182373 (`FAILED`) | `6d33fdce` | not on S3 (DAIS only, 0.8 GB, 8,386 files) |

## 2. The extended GLM-5.3 run of 2026-12-26 (the main run of the paper)

| run folder | what | settings | campaign jobs; re-evaluation jobs | re-evaluation (selected) | S3 size | S3 copy |
|---|---|---|---|---|---|---|
| `glm53-ext-oc20x20-exp2-2026-12-26` | one-change, experiment 2 | GLM-5.3, 20 x 20, 20 slots, 420 versions | 1194509 (14 h 54 min); 1194510 | 420 versions with a final; `pfoc-exp2-glm53-high-ext-1-v19` 73.05 +- 0.29 | 1.83 GB, 53,795 objects | complete |
| `glm53-ext-oc20x20-exp1-2026-12-26` | one-change, experiment 1 | GLM-5.3, 20 x 20, 20 slots; chain 5 cut (below) | 1194511, 1202267, 1252392; 1194512, 1202268 (final) | 403 of 420 versions with a final; `pfoc-exp1-glm53-high-ext-20-v20` 653.87 +- 0.19 | 83.82 GB, 54,767 objects | **incomplete** (below) |
| `glm53-ext-zs20-2026-12-26` | zero-shot, both experiments | GLM-5.3, 20 rules each | 1194513; 1194514 (exp2), 1194515 (exp1) | best exp2 69.57, exp1 646.81 | 222 MB, 4,480 objects | complete |

Commit `0414d8d6`. Sizes on DAIS: exp2 79.7 GB, 224,920 files, exp1 192.2 GB, 305,920 files, zero-shot 5.0 GB, 41,672 files.

**Chain 5 of experiment 1 and its jobs** (`sacct`, times CET):

| job | what | state |
|---|---|---|
| 1194511 | campaign, 2026-12-26 03:18 to 2026-12-27 03:14 | cut at the 24 h limit (`FAILED`) |
| 1194512 | re-evaluation after it, 18,225 slices | `COMPLETED` |
| 1202267 | campaign resubmitted, 2026-12-27 03:14 to 2026-12-28 03:11 | cut at the 24 h limit (`FAILED`), chain 5 then on version 15 (its v15 folder dates from 2026-12-28 02:21; versions 8 to 14 have no final run) |
| 1202268 | re-evaluation after it; reused 1194512's slices, played none (37 s) | `COMPLETED`: **the final re-evaluation** (`reevaluate/dais-one-change-exp1/summary.json`, written 2026-12-28 03:11) |
| 1252223, 1252224 | campaign and re-evaluation, submitted 2026-12-31 | cancelled before they started |
| 1252392, 1252394 | campaign (chain 5 from version 15) and re-evaluation | cancelled 2026-12-31: 1252392 after 38 min, mid version 15; 1252394 never started |

Chain 5 was cut on 2026-12-31 (Levin's decision); nothing writes to this run folder any more
and the run is final. Chain 5 has 14 versions recorded (v1 to v14; v4 to v6 and v8 to v14
without a final run) and a v15 folder from the cancelled job; v16 to v21 never started.

**S3 copy of `glm53-ext-oc20x20-exp1-2026-12-26`: completed by hand on 2026-12-31.** None of
its campaign jobs ended normally, so the end-of-campaign upload never ran; the command below
was run after the check described here (with `module load python-waterboa/2024.06`; it
reported the run as uploaded, and `campaign/` with 4 objects and chain 5's v15 folder with 4
objects are now listed on S3). What the check had found: The 413 scored or failed versions
(19 chains x 21 versions and chain 5's v1 to v14) are on S3 and match DAIS (keys and sizes;
MD5 of every manifest, state, instance and index file). Missing on S3 at the time of the check, 8 files:

- `campaign/` (the whole folder): `dais-one-change-exp1.json` (the campaign state, which
  `reevaluate.py` reads), `.log`, `.rows.json`, `.summary.md`;
- `chains/pfoc-exp1-glm53-high-ext-5/versions/pfoc-exp1-glm53-high-ext-5-v15/`
  (`manifest.json`, `state.json` with status `running`, `instance.json`, `pipeline.log`):
  the version cut by the cancellation.

Not uploaded by `run_store`, as in every run: `reevaluate/` (its result files were added by
hand, see above). The command that completed the S3 copy (it uploads only what differs, run on a DAIS login node with the bucket's credentials in
the environment and `AWS_ENDPOINT_URL=https://objectstore.hpccloud.mpcdf.mpg.de`):

```bash
cd /dais/u/levinb/algorithmic-institutions-restructure
PF_S3_URI=s3://chm-algorithmic-institutions/policy_finder/runs python3 scripts/policy_finder/run_store.py \
  sync /dais/fs/scratch/levinb/policy-finder-agents/run_folders/glm53-ext-oc20x20-exp1-2026-12-26
```

The S3 copy of this run is large (83.8 GB, against 1.8 GB for experiment 2): chains 3
(45.9 GB) and 10 (28.3 GB) carry large files their agents wrote into their versions' scripts
folders. Not checked further.

## 3. The RL reference of 2026-12-31

| run folder | what | jobs | re-evaluation | S3 |
|---|---|---|---|---|
| `rl-reference-exp1-2026-12-31` | experiment 1's deployed RL manager (`artifacts/manager/17_exp2_group_payoff_heavy_optimize/model/_manager.pt`, sha256 `11e34336...`, in the folder's `artifacts/`) played alone with the 21/22 v4 clones, `reevaluate.py --references-only` (`references/exp1_rl.yml`) on the extended experiment 1 campaign's setting | 1252677 (1252649 a test before it), both `COMPLETED` | seed 100000, 45 slices of 2000 episodes; unbatched, so its own seeds: 656.43 +- 0.18 (`reevaluate/rl-deployed-exp1/references.tsv`) | its `reevaluate/` result files and per-slice `score.json` are on S3 since 2026-12-31 (49 objects); the rest (the artifacts copy, 9.1 MB and 395 files in all) is on DAIS only. No `manifest.json` (not a campaign); commit `0414d8d6` per the job log |

## 4. The proprietary-model runs of November 2026 (converted)

Claude Opus 5.5 in Claude Code, run on the Raven/proxy setup of the time as one git branch
per instance; converted to the run-folder layout on 2026-12-18
(`policy_finder/runs/_conversion/`, the README on S3). **S3 only**: there is no DAIS copy,
and the earlier uploads they were built from were deleted after the conversion. Version counts
on S3 match the README's table. They were not re-evaluated on DAIS; the November experiment 2
winner `pf-20261008-3-v6` (October, `configs/managers/rule_based/`, not in these folders)
plays as a reference in every experiment 2 re-evaluation (72.32 +- 0.29).

| run folder | campaign | setting | code commit (`manifest.json`) | chains, versions on S3 | S3 size |
|---|---|---|---|---|---|
| `opus-exp2-2026-11` | `proxy-2026-11` | exp2, against `ah` | `45bb276c` | 12, 38 | 3.91 GB, 3,955 objects |
| `opus-exp1-2026-11` | `exp1-2026-11` | exp1 | `7e2af125` | 12, 36 | 1.48 GB, 4,143 objects |
| `opus-exp2-multi-2026-11` | `exp2-multi-2026-11` | exp2, several opponents | `040a3367` | 12, 36 | 4.60 GB, 3,983 objects |
| `opus-exp2-diff-2026-11` | `exp2-diff-2026-11` | exp2, pool difference | `148aab50` | 12, 36 | 97 MB, 3,291 objects |

Not verified: completeness against the original sources (they no longer exist); the job ids
of these runs (not recorded in the converted folders).

## 5. The labelling outputs

Placeholder: `s3://chm-algorithmic-institutions/policy_finder/labels/glm53-ext-2026-12-31/`,
the three raters' labels of the extended GLM-5.3 run (branch `handover-labeling`). On
2026-12-31 the prefix `policy_finder/labels/` does not exist yet. To be filled in when the
outputs are uploaded: rater models, jobs, commit, object count, size.

## 6. Human data and models the simulations read

Not in git (`docs/large_files.md`; `python scripts/fetch_large_files.py <glob>`). sha256 from
`docs/large_files.tsv`; "DAIS" is the copy the DAIS sims bind
(`/dais/fs/scratch/levinb/policy-finder-agents/artifacts/`, the experiments in
`/dais/u/levinb/algorithmic-institutions-restructure/experiments/`), checked by sha256; "S3"
is the key in the table, checked by size.

| file (repo path) | used by | sha256 | DAIS | S3 |
|---|---|---|---|---|
| `experiments/2group_8agent_50ep.csv` | human data of experiment 2 (training of the exp2 clones; the agents read it) | `27c6bdbe...` | matches | `experiment_2/human_human_2026/data/curated/2group_8agent_50ep.csv`, size matches |
| `experiments/pilot_random1_player_round_slim.csv` | training data of the exp1 clones 21/22 | `bccb1548...` | matches | not on S3 (an older version under `pre_experiment_1/rule_manager_pilot_2022/`; LFS history only) |
| `artifacts/artificial_humans/group_switching_contribution_50ep_vnode_stimulus_skip_herding_copula/model/architecture_node+edge+rnn__dataset_50ep__epochs_575.pt` | exp2 contribution clone (Levin's stack; its `.copula.json` is in git) | `ada5d2aa...` | matches | `experiment_2/autoresearch/campaign/contribution-copula-recalibrated/.../..._copula_recal/model/...epochs_575.pt`, size matches |
| `artifacts/artificial_humans/raven_script_22/model/rnn_False__dataset_full.pt` | exp2 timeout clone | `f9a19012...` | matches | `experiment_2/autoresearch/final_stacks/frontier/artifacts/...`, size matches |
| `artifacts/artificial_humans/switch_joint_exodus/model/architecture_mlp+rnn+edge__dataset_50ep_doubled.pt` | exp2 switching clone | `8a4ae4ad...` | matches | `experiment_2/autoresearch/campaign/switch-joint-exodus/...`, size matches |
| `artifacts/baselines/punishment_multinomial_timeout_severity_copula.joblib` | `ah`, the human-like punisher of exp2 | `e7713cb0...` | matches | in git (tracked) |
| `artifacts/behavioral_cloning/21_contribution_model_v4/model/architecture_node+edge+rnn__dataset_full.pt` | exp1 contribution clone | `25fa1f8f...` | matches | `experiment_1/models/contribution_clones/...`, size matches |
| `artifacts/behavioral_cloning/22_contribution_valid_model_v4/model/rnn_False__dataset_full.pt` | exp1 timeout clone | `3619927e...` | matches | `experiment_1/models/contribution_clones/...`, size matches |
| `artifacts/behavioral_cloning/23_punishment_autoregressive_v4/model/architecture_node+edge.pt` | exp1 human-like manager clone (reference) | `7e1bda81...` | matches | `experiment_1/models/humanlike_manager_clones/...`, size matches |
| `artifacts/manager/17_exp2_group_payoff_heavy_optimize/model/_manager.pt` | exp1 deployed RL manager (reference) | `11e34336...` | matches (in the RL reference's folder) | `experiment_1/models/rl_manager_deployed/...`, size matches |

The sim image is `/dais/fs/scratch/levinb/policy-finder-agents/images/algoinst.sif`, a byte
copy of Raven's (`infra/dais/common.sh` checks its sha256). The agents also read the
reference sims' per-round data, recreated on DAIS (`infra/dais/reference_sims.slurm.sh`);
not checked here.

## 7. Superseded runs

- `glm53-zs20-2026-12-25`: GLM-5.3 zero-shot with 40 slots; replaced by
  `glm53-zs20-s20-2026-12-25` (the server was too slow at 40 sessions).
- `dsv41-smoke-2026-12-24`, `mistral5-smoke-2026-12-24`: smoke runs replaced by
  `dsv41-smoke-2026-12-25` and `mistral5-smoke-2026-12-24b`; DAIS only.
- For the paper (`docs/plans/handover.md`, decision 5), GLM-5.3's extended run (section 2)
  is the main run; the DeepSeek-V4.1 runs appear only in the three-model comparison
  (section 1).
- The Opus runs (section 4) are the earlier proprietary-model results; their experiment 2
  winner `pf-20261008-3-v6` is superseded as the best two-group rule by
  `pfoc-exp2-glm53-high-ext-1-v19` (`docs/handover/winning_rules.md`), 72.32 against 73.05
  on the same seeds.

## Not verified

- File contents beyond size, except the manifest, state, instance and index files of the two
  extended one-change runs (MD5).
- The S3 copy of `code/` against the git commit it names.
- The Opus runs' completeness against their (deleted) sources.
- The labelling outputs (section 5): not uploaded yet.
