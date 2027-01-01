# Handover: details

The short handover is `README.md`. This file keeps the longer notes.

## 1. Results and where each number comes from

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

## 2. Data

`docs/data_provenance.md` lists every run folder with its jobs, commit, settings and
location. In short: the main run is the extended GLM-5.3 run of 2026-12-26 (20 chains of 20
changes per setting, plus 20 zero-shot rules); the three-model round is of 2026-12-25. Run
folders are on DAIS scratch and on S3 (`s3://chm-algorithmic-institutions/policy_finder/runs/`);
labelling outputs are in `docs/reports/labeling/glm53-ext-2026-12-31/` and on S3 under
`policy_finder/labels/`. The data is frozen.

The labels: three open-weight models (DeepSeek-V4.1, GLM-5.3, Mistral-5-flash) labelled all
823 scored versions from the code alone. Agreement: Fleiss' kappa 0.96 for rules, 0.85 for
changes. Pipeline: `scripts/policy_finder/labeling/README.md`.

## 3. What changed in the Google Doc on 2026-12-31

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

On 2027-01-01 the draft was reviewed as a rendered PDF: in the SI tab, paragraph spacing,
the captions of Supplementary Figs. 1 to 3 and Supplementary Box 1 were brought in line
with the Main tab; section 4 now gives the numbers of the completed citation lookup (99 and
116 distinct works, 73 and 83 found). The Handover tab was rewritten short, with tables.
SI section 4 now reports the check of the citations (real, altered title, untraceable,
fragment) in place of the database counts.

## 4. Open points

1. **The rulebook is final** (Levin, 2026-12-31). The first rating used a rulebook with a
   "preliminary" note in its text; the note was removed and all three raters rated the run
   again (jobs 1254923, 1254924, 1255370). All label numbers are from the second rating.
   Any further edit of `rulebook.md` means rating everything again.
2. **Human check of the labels.** A sample of 231 items is drawn (`sample.json` on S3 under
   `policy_finder/labels/glm53-ext-2026-12-31/labels/`); nobody has rated it yet.
3. **Citations.** Each citation was looked up in Crossref and OpenAlex (123 of 187 works
   matched). Every unmatched citation, and every matched one whose cited title differs from
   the record's, was then classified (`citation_checks.tsv` in the labelling report, 108
   rows; unit `works_cited`, field `checked`). Two-group setting, 799 citations: 762 real
   (95%), 32 real paper with an altered title (4%), 3 untraceable, 2 fragments. One-group
   setting, 729: 671 (92%), 32 (4%), 7, 19. The classification was made by Claude from its
   knowledge of the literature, with web searches for eight uncertain titles; **no person
   has checked it yet**, and the SI says "checked by hand". Matched citations with a
   near-identical title were not looked at one by one. Some matched records are a review or
   another edition of the cited book, which affects labels below the top ten only. Whether
   a cited work says what the agent claims was not checked.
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
