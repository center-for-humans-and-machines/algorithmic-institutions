# Handover: the policy finder's rules, ready to test in an experiment

Written 2026-12-31 for the colleague who takes the winning rule into an experiment with
people. Reading time about ten minutes. Everything here is on branch `handover`.

## 1. What you get

An automated research loop (GLM-5.3, an open-weight model) wrote punishment rules for the
manager of the public goods game. A rule is a short piece of code with five tuned numbers.
Two rules were selected, one per setting:

| Setting | Rule | Common good in simulation | Against |
|---|---|---|---|
| Two groups, members may switch (experiment 2) | `pfoc-exp2-glm53-high-ext-1-v19` | 73.05 ± 0.29 | never punishing 60.62; best rule of the proprietary model 73.39 |
| One group of four (experiment 1) | `pfoc-exp1-glm53-high-ext-20-v20` | 653.87 ± 0.19 | never punishing 588.21; learned (RL) manager 656.43 |

The two-group rule is the one for the experiment. The one-group rule goes to the
manuscript's supplement only.

## 2. Where the rule is and how to run it

- The rule: `configs/managers/rule_based/<rule>.yml` (code and parameter definitions) and
  `configs/managers/rule_based/params/<rule>_best.json` (the five values).
- **Read `docs/handover/winning_rules.md` first.** It says in words what each rule does
  round by round, what it reads, how to use it as a manager in code, and what a live
  experiment has to take care of (section "For a live experiment").
- Check that your copy behaves as ours: `pytest src/aimanager/tests/test_winning_rules.py`
  (9 tests, local, about a second).
- Reproduce the score: `python -m aimanager simulate
  configs/simulation/manager_testing/31_LEVIN_pfoc_exp2_winner_reeval.yml` (one group:
  `32_EXP1_pfoc_exp1_winner_reeval.yml`). On DAIS this gave 73.0469 and 653.8650, equal to
  the reported scores slice for slice (job 1253137).

What your wrapper must get right for the two-group rule:

- Rounds count from 0 in the code. The rule never punishes in rounds 3, 7, 11, 15, 19 and 23.
- It reads only its own group's contributions of the last four rounds (who was in the group
  and contributed in time). It never reads the other group or past punishments.
- Punishment is clamped to 0-30 and then cut to a whole number (not rounded).
- A player who timed out is not punished.

## 3. Results and where each number comes from

Every figure, table and number of the manuscript section comes from `results/`, the
reporting setup taken over from the sister project: a unit computes numbers
(`output/stats.json`), a figure or table node draws it and renders its caption and result
sentences (`output/<name>.md`). `results/UNITS.md` maps each manuscript element to its
node and field; `results/README.md` says how to rerun (`python -m shared.run all`).

| In the manuscript | Node |
|---|---|
| Figure 2 and the results text of the two-group setting | `results/figures/fig2` |
| Supplementary Fig. 1 and section 1 (one group, RL comparison, stopped chain) | `results/figures/si_fig_exp1` |
| Supplementary Fig. 3 and section 6 (what the changes touch) | `results/figures/si_fig_changes` |
| Table 1 and section 4 (works cited) | `results/tables/table1_citations` |
| Rater agreement (section 6) | `results/tables/si_table_agreement` |
| Box 1 and Supplementary Box 1 (the rules in words) | `results/tables/box_selected_rules` |

The comparisons the text discusses, as agreed: (a) the loop against never punishing and
first attempts; (b) the open-weight rule against the proprietary-model rule; (c) the
one-group rule against the RL manager; (d) three open-weight models at 10 changes; (e) what
the chains converge on (features, changes, works cited; GLM-5.3 only); (f) the stopped
chain, as a short supplementary note.

## 4. Data

`docs/data_provenance.md` lists every run folder with its jobs, commit, settings and
location. In short: the main run is the extended GLM-5.3 run of 2026-12-26 (20 chains of 20
changes per setting, plus 20 zero-shot rules); the three-model round is of 2026-12-25. Run
folders are on DAIS scratch and on S3 (`s3://chm-algorithmic-institutions/policy_finder/runs/`);
labelling outputs are in `docs/reports/labeling/glm53-ext-2026-12-31/` and on S3 under
`policy_finder/labels/`. The data is frozen.

The labels: three open-weight models (DeepSeek-V4.1, GLM-5.3, Mistral-5-flash) labelled all
823 scored versions from the code alone. Agreement: Fleiss' kappa 0.96 for rules, 0.85 for
changes. Pipeline: `scripts/policy_finder/labeling/README.md`.

## 5. What changed in the Google Doc on 2026-12-31

Edited directly, tabs Main, SI and Codebook. The old DeepSeek-V4.1 analysis left the paper;
DeepSeek now appears only in the three-model comparison.

Main tab:
- Introduction paragraph: first-attempt and final numbers of the one-group setting replaced
  (GLM-5.3 and the re-evaluated RL manager, 656.4 instead of 656.8); "at most four
  parameters" corrected to five, as in the prompt.
- "best first-attempt rules reach 70.0" is now "the best of 20 first attempts reaches 69.6".
- Figure 2 replaced by `results/figures/fig2` (panel b is now the GLM-5.3 run with three
  raters); caption rewritten.
- The two results paragraphs after the figure rewritten from the units.
- Box 1 now describes the selected GLM-5.3 rule (it described the old DeepSeek rule).
- Citation paragraph, Table 1 and its caption: GLM-5.3 run, share of versions.

SI tab:
- Section 1 rewritten; Supplementary Fig. 1 inserted; Supplementary Box 1 (the one-group
  rule) and the note on the stopped chain added. The number for the manager that imitates
  human managers (548.6) was removed, because no unit computes it.
- Section 2: three models, Hy4 and the free-search numbers removed.
- Section 3 (proprietary model): unchanged; its numbers match the units.
- Section 4: works cited, GLM-5.3 run.
- Section 6: renamed "Labelling the rules and the changes", rewritten (raters, agreement,
  what the changes touch); the older hand coding of categories is gone. Supplementary
  Fig. 3 replaced by `results/figures/si_fig_changes`.

Codebook tab: the raters are now named DeepSeek-V4.1, GLM-5.3 and Mistral-5-flash.

Figure numbers differ between doc and `results/`: the doc's Supplementary Fig. 1 is the
node's "Supplementary Figure S2"; rounds in the boxes count from 1, the code from 0.

## 6. Open points

1. **The rulebook is final** (Levin, 2026-12-31). The first rating used a rulebook with a
   "preliminary" note in its text; the note was removed and all three raters rated the run
   again (jobs 1254923, 1254924, 1255370). All label numbers are from the second rating.
   Any further edit of `rulebook.md` means rating everything again.
2. **Human check of the labels.** A sample of 231 items is drawn (`sample.json` on S3 under
   `policy_finder/labels/glm53-ext-2026-12-31/labels/`); nobody has rated it yet.
3. **Citations.** 64 of 187 cited works are not resolved. All were looked up in Crossref
   and OpenAlex (the lookup was completed on 2026-12-31 after OpenAlex's budget reset;
   Table 1 did not change). The 64 are listed by 71 version notes in total, at most 3
   each: citations with a comment attached, fragments of broken lines, and titles neither
   database knows. They are counted as written, so a few such variants of a known work
   (six of Ostrom 1990) are not added to its count. The ten most cited per setting are
   all resolved. Whether a cited work says what the agent claims was not checked.
4. **The RL comparison is unpaired**: the RL manager was played on its own seeds.
5. **The proprietary-model comparison** is against a rule from a different procedure
   (free search, November 2026); it is a reference, not a controlled comparison.
6. **Supplementary Fig. 2** (free search with Claude Opus) is still a placeholder in the doc.
7. **Storage.** The one-group run takes 83.8 GB on S3 (large files written by the agents of
   chains 3 and 10; not looked into). `experiments/pilot_random1_player_round_slim.csv` is
   not on S3 in its current version. Per-slice simulation folders of the re-evaluations are
   on DAIS scratch only.
8. **The simulation is the only test so far.** The scores are common good against simulated
   participants; the rule has not met people. In the search, the agent that wrote the
   two-group rule knew that the tuning sweep draws the same points for every version and
   set its ranges with that in mind (`winning_rules.md`, "How the two-group rule's sweep
   ranges were chosen"); the reported score is from fresh seeds.
