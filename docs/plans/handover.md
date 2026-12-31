# [ACTIVE] Handover of the policy finder to a colleague

Agreed with Levin on 2026-12-31. The colleague tests the winning two-group rule in an
experiment and builds the wrapping code; everything he needs is inside this repo. Claude
runs the steps without further input and keeps this file current (commit and push after each
change). Branch: `handover`, on top of `main` (pull request #264 with the restructure was merged by
Levin on 2026-12-31; the session's token cannot merge, so Levin also merges the handover
pull request).

## Decisions

1. Raters for the labelling: DeepSeek-V4.1, GLM-5.3 and Mistral-5-flash. Hy4 is out. GLM rates
   its own rules (raters see code only, chain names masked); the text says so.
2. Labelled: the extended GLM-5.3 run only (both experiments, chains and zero-shot).
3. Winning rules documented: the two-group rule `pfoc-exp2-glm53-high-ext-1-v19` (goes to the
   experiment) and the one-group rule `pfoc-exp1-glm53-high-ext-20-v20` (Supplementary
   Information only).
4. Comparisons in the results text: (a) the loop against never punishing and against first
   attempts; (b) the open-weight winner against the proprietary-model rule; (c) the one-group
   setting against the RL manager; (d) the three open-weight models at 10 changes; (e) what
   the chains converge on, features over changes and works cited, GLM-5.3 only; (f) chain 5
   of experiment 1 as a short supplementary note.
5. GLM-5.3 is the main run of the paper; the earlier DeepSeek-V4.1 run leaves it and
   DeepSeek appears only in the three-model comparison.
6. The Google Doc (Main and SI tabs) is edited directly; every change is listed in the
   handover document.
7. The handover document lives in `docs/handover/` and as a tab of the Google Doc.
8. The colleague uses the rule inside this repo only (config, values, description, inputs,
   a test that plays it in the simulator).
9. Chain 5 of experiment 1 is cut after version 14 (decided 2026-12-31, after first deciding to
   finish it; details in `final-runs-state.md`). The data of all runs is frozen.

## Steps

| # | Step | Branch | State |
|---|---|---|---|
| 1 | Data frozen: chain 5 cut, experiment 1 re-evaluation 1202268 is final | (cluster) | done 2026-12-31 |
| 2 | Labelling pipeline ported, three raters, agreement report, citations table | `handover-labeling` | merged into `handover` 2026-12-31: 823 versions, 1517 items per rater, no invalid rating; results in `docs/reports/labeling/glm53-ext-2026-12-31/`, on DAIS and on S3 (`policy_finder/labels/glm53-ext-2026-12-31/`). Open: 70 of 188 cited works unresolved because OpenAlex's anonymous budget ran out; rerun `references.py` after the reset and recompute the citation unit |
| 3 | Result reporting setup of `llm-strategic-tuning` (`levin/results-skeleton-fig5`) ported; units, figures, tables | `handover-results` | merged into `handover` 2026-12-31; comparisons (a) to (d) and (f) computed; the labelling units, Fig. 2b, Table 1 and the agreement table wait for the labelling files (copy them to `results/data/search/labels/`, rerun the three preprocess steps and `shared.run all`). Finding: the run folders on S3 have no `reevaluate/` folder; the data was pulled from DAIS |
| 4 | Winning rules as configs with values, description, test; data provenance file | `handover-rules` | merged into `handover` 2026-12-31: `docs/handover/winning_rules.md`, `docs/data_provenance.md`, rule configs, sim configs 31/32, `test_winning_rules.py`; both scores reproduced on DAIS (job 1253137). S3 completed by hand afterwards (experiment 1 run folder synced, re-evaluation result files uploaded for all runs) |
| 5 | Branches merged into `handover`; labelling and citation units computed on the final data | `handover` | done 2026-12-31: all 8 units, 2 figures, 2 tables built; 32 tests pass |
| 6 | Google Doc: figures, tables, numbers and text from the units' output | (doc) | done 2026-12-31: Main, SI and Codebook tabs edited from the nodes' rendered text; the changes are listed in `docs/handover/README.md` section 5 |
| 7 | Handover document, in the repo and as a doc tab; pull request | `handover` | done 2026-12-31: `docs/handover/README.md` and the doc tab "Handover"; pull request opened. The rulebook is accepted as final (Levin, 2026-12-31); at his request the "preliminary" note was removed from it and the run rated again (jobs 1254923, 1254924, 1255370); units, doc and handover document updated. Left: the citation lookup rerun after OpenAlex's budget resets (20:33 UTC) |

## Notes for the orchestrating session

- 2026-12-31: the results agent was asked for more units on branch `handover-results-2` (first
  attempts against RL, the proprietary campaign's first generation, the selected chain's
  path, a unit and supplementary figure on the changes, `selected_rules` with a rule box,
  author names in Table 1, a table manuscript element -> node). The Google Doc is updated
  after it is merged; every number in the doc must come from a rendered node text.
- The Google Doc today (Main, SI, Codebook tabs) still holds the old DeepSeek analysis in:
  the first-attempt numbers of the introduction, the results paragraphs after Figure 2, Box 1
  (the old rule), Table 1, SI sections 1, 2, 4 and 6, Supplementary Fig. 3, and the Codebook
  tab names Hy4 as a rater and calls the rulebook preliminary. The rulebook was applied to
  the full run as drafted; Levin has to say whether that stands.

- The three agents were told on 2026-12-31 that the data is frozen. The S3 copy is complete
  since 2026-12-31 (see `docs/data_provenance.md`); `results/strands/search/generate/reevaluation/pull.py --source s3`
  can now be tried in place of DAIS.
- The RL reference of experiment 1 is in `run_folders/rl-reference-exp1-2026-12-31/` on DAIS
  (656.43 +- 0.18, own seeds).
