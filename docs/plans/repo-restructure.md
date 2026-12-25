# [ACTIVE] Restructure the repository around the open-weight policy finder

Approved by Levin on 2026-12-18. Branch `restructure`, cut from
`policy-finder-open-weight-pruned`.

## Goal

1. The code from before the autoresearch stays as it is, with two changes: the clone stack
   found in the clone search is the one clone setup of experiment 2, and code that neither
   the experiment 1 models nor the experiment 2 stack uses goes.
2. The Claude-based policy finder is parked at a tag and removed.
3. The open-weight policy finder on the cluster is the one policy finder, laid out to match
   the manuscript.
4. Runs no longer live in git. A run is a folder with code, data, artifacts and agent
   traces, archived on S3.

The analysis scripts are organised in a second step, not here.

## Decisions (Levin, 2026-12-18)

- **Clone stack:** `24_LEVIN`. The manuscript describes the clone search as autoresearch
  guided by human oversight, without detail.
- **Clone autoresearch tooling:** tagged and removed, like the Claude policy finder.
- **Claude proxy:** removed; Raven is reached by the SSH scripts.
- **Order:** restructure first, then the final run, as a clean rerun on the new layout. The
  earlier open-weight runs on DAIS scratch are not converted.
- **Opus runs:** exported once into the run-folder layout on S3 (the SI refers to them).
- **Remote branches:** deleted, after a bundle of all refs is on S3. Kept: `main`,
  `experiment`, `dev`, `policy-finder-labeling`, and until decided
  `feat/llm-manager-serving`, `llm-manager-prompt`, `opencode-tool-budget`,
  `annot/step-classification`, and `policy-finder-dais-review` (the head of PR #263).
- **History** is not rewritten.

## Run folders

A run is one folder, `PF_RUNS` (one per campaign job and model). The pipeline works in it on
cluster scratch and syncs its record to S3; S3 is the archive, not the working copy. Git
holds the code only: no instance branches, no worktrees, no commits by the pipeline.

```
<run>/
  manifest.json              when, the code commit (and whether the checkout was clean),
                             the campaign files, the model, the image checksums
  code/                      the code repository at that commit (git archive, once per run)
  chains/<name>/
    index.json               the chain's recorded files: repo path -> sha256, version
    versions/<stem>/
      manifest.json          name, version, parent (the version it changes), mode, setting,
                             model, status, score, and every file with its sha256
      instance.json          the version's instance file
      rule/<stem>.yml
      notes/<stem>.md
      scripts/               the chain's scripts folder as this version left it
      sims/configs/          the sweep's and the final run's sim configs
      sims/sweep/            sweep.json, landscapes.json, final/ (the final run)
      traces/<agent run>/    the transcripts of every attempt, also failed ones
      state.json  pipeline.log  report.md
  campaign/                  the campaign's state and logs
  worktrees/ exports/ local_cluster/ locks/     working folders, not archived
```

### What replaces what

| Git did | Now |
|---|---|
| Branch `policy-finder/<name>`, a sparse worktree | `worktrees/<name>`: a plain folder, the paths of `instance_paths` copied from `code/`, plus the chain's own files at their repo paths |
| `git commit` of the rule, notes, configs, sweep | `run_store.record`: the files copied into `versions/<stem>/`, their hashes into the version's manifest and the chain's `index.json` |
| `git status`, `git diff` since `start_commit` (the acceptance check) | `run_store.changed`: the working folder against `code/` and `index.json`; anything outside the version's write paths fails |
| `git checkout HEAD -- path`, `reset --hard`, `clean` | `run_store.restore`: the path back to its recorded state (from `code/` or the version folders) |
| `git archive <commit>` as the sims' snapshot | `code/` copied, the chain's recorded files laid over it; the snapshot's id is a hash of the code commit and those files |
| Merging the base into the branch for a new version | Nothing: a run keeps one code commit |
| `git show <branch>:<file>` in the re-evaluation | The version folders |

- A finished version (scored or failed) is frozen: recording one of its files with other
  content is refused. A running version may record its own files again, since a step redone
  after a kill writes them again. The acceptance check fails any change to an earlier
  version's files.
- Lineage is `parent` in the version's manifest.
- The agent's view is built by the export step as before, from the working folder.
- `*.parquet` (the per-round data of the sims) is not archived unless `PF_ARCHIVE_PARQUET=1`:
  a sweep's is hundreds of MB.
- `run_store.py sync` uploads the manifest, `code/`, the chains' version folders and
  `campaign/` to `$PF_S3_URI/<run name>/`; the pipeline calls it for a version when it is
  scored or failed (a failed upload is logged, never a failed version), the campaign at its end.

## The final runs (decided 2026-12-25, Levin)

Run by Claude without further input, in three steps. The state of the jobs is in
`docs/plans/final-runs-state.md`.

1. **Gates.** Smoke stage per model (DeepSeek and Mistral passed on 2026-12-25; GLM-5.3),
   the resume stage (DeepSeek), a load test of Mistral at 40 sessions at once, a
   re-evaluation of a smoke run, the prompt check against the manuscript's Prompts tab
   (identical, 2026-12-25), then `restructure` merged into `main`.
2. **Cross-model round**, the same design for DeepSeek-V4.1-Flash, GLM-5.3 and Mistral 5
   Flash: 10 chains of 10 changes and 20 zero-shot rules per experiment, each re-evaluated
   on common seeds. All three are reported. Hy4 (about ten times slower) is the
   replacement if Mistral fails; Kimi K3.1 Pro stays parked.
3. **Extended run** on one model, on fresh chains: 20 chains of 20 changes and 20 zero-shot
   rules per experiment, re-evaluated.

**The model of the extended run** (Levin, 2026-12-25, replacing an earlier rule that
preferred Mistral): DeepSeek-V4.1-Flash by default, as the model that costs least to run
here, unless another model of step 2 is clearly superior (re-evaluated median chain, judged
by eye). It is "the model of the extended analysis", not "the best model"; all models of
step 2 are reported.

**If Mistral does not hold up** (the load test or its step 2 campaigns fail on the model
server and 12 hours of debugging do not fix it): it is dropped, and Hy4 takes its place in
step 2.

## Steps

| # | Step | State |
|---|---|---|
| 1 | Tags `pre-restructure-2026-12-18` (main) and `pre-restructure-open-weight-pruned-2026-12-18`, pushed | done |
| 2 | Bundle of all 220 refs, on S3 at `code_repo/bundles/` (sha256 checked after upload) | done |
| 3 | Remove the Claude proxy; image build files to `infra/images` | done |
| 4 | Remove the clone autoresearch tooling | done |
| 5 | Remove `run/archive` and `manager/archive` | done |
| 6 | Remove the sim configs of the stacks not in use | done |
| 7 | Remove unused training configs, baseline bundles and model options | open, needs the tests on Raven |
| 8 | Run-folder storage layer in the pipeline (`run_store.py`), with tests | done; not yet run on a cluster |
| 9 | Smoke campaign on DAIS on the new layout | open |
| 10 | Opus runs in the run-folder layout on S3: four campaigns under `policy_finder/runs/` (its README says what each holds and what was not kept) | done; the old `policy_finder/pf_runs/` and `spawner_runs/` are left as they were |
| 11 | Delete the remote branches (202 deleted, every tip checked against the bundle) | done |
| 12 | Final run | open |

## Notes from the build

- **Storage layer (step 8).** `scripts/policy_finder/run_store.py` holds init, new_chain,
  record, changed, restore, archive_version and sync. A record's id is its snapshot's id.
  A run keeps the code it started with; a job on a newer checkout warns and runs the run's
  code, so new code needs a new `PF_RUNS`. `PF_BASE` only names the commit copied into
  `code/`. A version is uploaded when it is scored or failed, the whole run (with
  `campaign/`) at the end of a campaign.
- **Not run on a cluster yet:** the Slurm scripts, `stages_selftest`, `export_check.sh`,
  real uploads from DAIS, the locks on GPFS, snapshots inside Apptainer, `reevaluate.py` on a
  real run. Step 9 is where these are checked.

- **The agent image builds on the former proxy image.** `Dockerfile.opencode` starts from
  it, so both Dockerfiles stay, unchanged in content: the agent SIF on DAIS is pinned by
  sha256. The base still installs Claude Code; slimming it means a rebuild.
- **`notes/autoresearch_log` stays.** It documents the mechanisms of the stack in use and
  the code refers to it.
- **Left for the second step:** the rule configs and sim configs of the Claude runs
  (`pf-2026*`, `26_` to `34_`), with the analysis scripts that read them, and the reports on
  those runs.
- **The stack is not renamed.** `LEVIN` is in the names of sim outputs on S3 and in
  `docs/large_files.tsv`; a rename would break the fetch of existing results.
- **Step 7 is tangled.** The kept punisher's training config is built from two others
  (current-contribution, then ceiling), and tests load other baseline bundles. Each removal
  there has to be checked against the test suite.
