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

The pipeline works on cluster scratch and syncs a version to S3 when it is scored; S3 is
the archive, not the working copy.

```
<run>/
  manifest.json            campaign file, model, setting, code commit, seeds
  code/                    the code repository at that commit (once per run)
  chains/<chain>/<version>/
    manifest.json          parent version, generation, attempts, sha256 of every file
    rule/                  the rule config and its params
    notes/                 the agent's notes, whole
    sims/                  sweep and final-run results
    traces/                one folder per agent attempt: transcript, events, status
  campaign/                the campaign's state and logs
```

- A version folder is written once. Lineage is the parent link in its manifest.
- The agent's view is still built by the export step, from the chain's ancestors: capped
  notes, compact sweep tables, the rule files, no traces. It starts empty and copies in,
  so another chain's files cannot be in it.
- The sims run on `code/` plus the version's rule, not on a snapshot of an instance branch.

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
| 8 | Run-folder storage layer in the pipeline, with tests | open |
| 9 | Smoke campaign on DAIS on the new layout | open |
| 10 | Opus runs in the run-folder layout on S3 | open: they are on S3 in the old layout (`policy_finder/pf_runs/`), to be converted once step 8 fixes the layout |
| 11 | Delete the remote branches (202 deleted, every tip checked against the bundle) | done |
| 12 | Final run | open |

## Notes from the build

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
