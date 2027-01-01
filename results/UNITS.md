# Units

One row per unit; `dag.json` is the full graph. A unit's numbers are
`<unit>/output/stats.json`. Comparisons as agreed in `docs/plans/handover.md` (decision 4).

| Unit | Comparison | Reads | Used in | State |
|---|---|---|---|---|
| `loop_vs_baselines` | (a) the loop against never punishing and first attempts, per experiment | chains, versions, references, slices | Fig. 2a, Fig. S2a, their text | computed (exp1 final: chain 5 cut) |
| `open_weight_vs_proprietary` | (b) the open-weight winner against the proprietary-model rule; the proprietary campaign's best first rule and its shape | versions, references, slices, proprietary | text of Fig. 2 and Fig. S2 | computed |
| `exp1_vs_rl` | (c) experiment 1 against the RL manager, share of its gain (unpaired), also for the best and the median first attempt | chains, versions, references | text of Fig. S2 | computed |
| `three_models` | (d) three open-weight models at 10 changes, mean and bootstrap band, each model's selected rule, zero-shot | chains, versions | Fig. 2c, Fig. S2c, their text | computed |
| `stopped_chain` | (f) chain 5 of experiment 1 as counts | versions, chains | caption and text of Fig. S2 | computed |
| `features_over_changes` | (e) features of the chains' best rules over changes; of the zero-shot rules; of the selected rule | chains, labels, versions | Fig. 2b, Fig. S2b, their text | computed |
| `changes_made` | (e) the changes: features touched per change, early and late, kept by feature, kind and operation; the selected rule's chain step by step | chains, versions, labels, changes | Supplementary figure on the changes; text of Fig. 2 and Fig. S2 | computed |
| `rater_agreement` | (e) agreement of the three raters | agreement | supplementary agreement table | computed |
| `works_cited` | (e) works cited, per version | citations, versions | Table 1 | computed |
| `selected_rules` | the two selected rules: parameters, and what their code does with these values | rules | Box 'The rule the loop arrived at' | computed |

## Manuscript element -> node

Every figure, table and group of results sentences, the node whose rendered `.md` holds it,
and the unit and `stats.json` field each number comes from. `<e>` is `exp2` (two
groups) or `exp1` (one group); a figure's or table's text is `output/<name>.md`.

| Manuscript element | Node (rendered text) | Unit: stats field |
|---|---|---|
| Figure 2a, the chains (two groups) | `figures/fig2` | `loop_vs_baselines`: `exp2.curves`, `mean`, `best_chain.points`, `zero_shot.scores`, `never_punishing`, `proprietary` |
| Figure 2b, features of the best rules so far | `figures/fig2` | `features_over_changes`: `exp2.share` |
| Figure 2c, three models | `figures/fig2` | `three_models`: `exp2.<model>.mean`, `low`, `high` |
| Results: the loop against never punishing and first attempts | `figures/fig2`, `figures/si_fig_exp1` | `loop_vs_baselines`: `<e>.mean`, `median`, `final`, `selected` (`vs_never_punishing`, `vs_zero_shot`), `zero_shot`, `best_chain` |
| Results: against the proprietary-model rule; the proprietary campaign (12 first rules, 6 generations on 4 lineages, best first rule) | `figures/fig2`, `figures/si_fig_exp1` | `open_weight_vs_proprietary`: `<e>.difference`, `gain_ratio`, `open_weight.gain`, `proprietary.gain`, `proprietary_first`, `proprietary_campaign` |
| Results: three open-weight models at 10 changes | `figures/fig2`, `figures/si_fig_exp1` | `three_models`: `<e>.<model>.final`, `<e>.<model>.selected`, `<e>.<model>.zero_shot.selected` |
| Results: what the chains converge on; features of the zero-shot rules and the selected rule | `figures/fig2`, `figures/si_fig_exp1` | `features_over_changes`: `<e>.final`, `<e>.zero_shot.count`, `share`, `<e>.selected.features` |
| Results: what the chain of the selected rule did when | `figures/fig2`, `figures/si_fig_exp1` | `changes_made`: `<e>.selected_chain` (`steps`, `kept`, `first_kept_touching`); `loop_vs_baselines`: `<e>.best_chain.points[].best_so_far` |
| Supplementary Figure S2a-c, one group | `figures/si_fig_exp1` | as Figure 2, with `exp1` |
| Results: against the RL manager, shares of its gain (selected, proprietary, mean of chains, best and median first attempt) | `figures/si_fig_exp1` | `exp1_vs_rl`: `rl`, `rl_gain`, `<rule>.share_of_rl_gain`, `<rule>.vs_rl` for `selected`, `proprietary`, `chains_mean`, `zero_shot_best`, `zero_shot_median` |
| Caption and results: the stopped chain | `figures/si_fig_exp1` | `stopped_chain`: `lineage`, `counts`, `numbers`, `last_finished`, `best` |
| Supplementary figure: what the changes touch (replaces 'Kind of idea implemented at each change') | `figures/si_fig_changes` | `changes_made`: `<e>.per_change` (`rated`, `count`, `share`) |
| Results: changes kept, by kind, operation and feature; early against late | `figures/si_fig_changes` | `changes_made`: `<e>.kept_share`, `by_kind`, `by_operation`, `rated` (`share`, `kept_share`, `touching`, `early`, `late`) |
| Table 1, works cited | `tables/table1_citations` | `works_cited`: `<e>.one_change.top` |
| Results: sources named, works per version, versions naming none | `tables/table1_citations` | `works_cited`: `<e>.one_change.any_source`, `works`, `found`, `median_works`, `median_works_citing`, `no_work`, `no_work_share` |
| SI section 4: citations checked (real, altered title, untraceable, fragment) | `tables/table1_citations` | `works_cited`: `<e>.one_change.citations`, `checked.<class>.citations`, `share`, `versions` |
| Supplementary table, rater agreement, and its results | `tables/si_table_agreement` | `rater_agreement`: `<item>.features`, `<item>.pooled_fleiss_kappa`, `<item>.exact_all`, `consistency` |
| Box 'The rule the loop arrived at' (two rules) and its parameter table | `tables/box_selected_rules` | `selected_rules`: `<e>.parameters`, `<e>.does` (`exp2`: `target`, `rate`, `truce_rounds`, `dose_gone_from`, `cap_shortfall_round_0`, `smallest_late_shortfall`; `exp1`: `threshold`, `dose`, `punishing_rounds`, `free_rounds`, `max_surcharge`, `punishment`) |
