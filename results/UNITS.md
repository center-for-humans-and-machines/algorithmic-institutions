# Units

One row per unit; `dag.json` is the full graph. A unit's numbers are
`<unit>/output/stats.json`. Comparisons as agreed in `docs/plans/handover.md` (decision 4).

| Unit | Comparison | Reads | Used in | State |
|---|---|---|---|---|
| `loop_vs_baselines` | (a) the loop against never punishing and first attempts, per experiment | chains, versions, references, slices | Fig. 2a, Fig. S2a, their text | computed (exp1 final: chain 5 cut) |
| `open_weight_vs_proprietary` | (b) the open-weight winner against the proprietary-model rule | versions, references, slices | text of Fig. 2 and Fig. S2 | computed |
| `exp1_vs_rl` | (c) experiment 1 against the RL manager, share of its gain (unpaired) | chains, versions, references | text of Fig. S2 | computed |
| `three_models` | (d) three open-weight models at 10 changes, mean and bootstrap band, zero-shot | chains, versions | Fig. 2c, Fig. S2c, their text | computed |
| `stopped_chain` | (f) chain 5 of experiment 1 as counts | versions, chains | caption and text of Fig. S2 | computed |
| `features_over_changes` | (e) features of the chains' best rules over changes | chains, labels | Fig. 2b, Fig. S2b, their text | awaits the labelling |
| `rater_agreement` | (e) agreement of the three raters | agreement | supplementary agreement table | awaits the labelling |
| `works_cited` | (e) works cited | citations, versions | Table 1 | awaits the labelling |
