# Handover: testing the selected punishment rule with people

Status 1 January 2027. The same text is the tab "Handover" of the manuscript draft.
Longer notes (results nodes, data, what changed in the draft, open points): `details.md`.

## In short

- An automated research loop with the open-weight model GLM-5.3 wrote punishment rules for the manager of the public goods game. One rule is selected for the two-group experiment.
- In simulation it raises the common good from 60.6 (never punishing) to 73.0.
- It has only met simulated participants. The test with people is the next step, and the wrapper that connects the rule to the experiment is yours to build.

## The rule

| Setting | Rule | Common good | Never punishing |
|---|---|---|---|
| Two groups, members may switch (Experiment 2). **The one to test.** | `pfoc-exp2-glm53-high-ext-1-v19` | 73.0 | 60.6 |
| One group of four (Experiment 1). For the supplement only. | `pfoc-exp1-glm53-high-ext-20-v20` | 653.9 | 588.2 |

What the two-group rule does (Box 1 in the Main tab):

- **A target that follows the group.** The group's mean contribution over the last four rounds, moved 30% of the way towards 9 points.
- **Punishment in proportion to the shortfall** below the target, up to 30 points.
- **Strict early, lenient late.** 5.9 points per point of shortfall in the first round, falling to 0.12 by round 14.
- **Quiet before a switching decision.** Nobody is punished in rounds 4, 8, 12, 16 and 20, and in the final round 24.

## Where to find it

Repository `algorithmic-institutions`, branch `handover` (pull request 265; on `main` once it is merged).

| What | File |
|---|---|
| The rule in words and notes for a live experiment. **Read this first.** | `docs/handover/winning_rules.md` |
| Rule code | `configs/managers/rule_based/pfoc-exp2-glm53-high-ext-1-v19.yml` |
| Parameter values | `configs/managers/rule_based/params/pfoc-exp2-glm53-high-ext-1-v19_best.json` |
| Test | `src/aimanager/tests/test_winning_rules.py` |
| Simulation that reproduces the score | `configs/simulation/manager_testing/31_LEVIN_pfoc_exp2_winner_reeval.yml` |


## First steps

1. Read `docs/handover/winning_rules.md`.
2. Run `pytest src/aimanager/tests/test_winning_rules.py` (9 tests, about a second). It checks that your copy of the rule behaves as ours.
3. Optional: reproduce the score of 73.0 with `python -m aimanager simulate` and the simulation config above, on a GPU node.

## What the wrapper must get right

- **Round numbers.** The code counts rounds from 0, the text from 1. In the code, nobody is punished in rounds 3, 7, 11, 15, 19 and 23.
- **Inputs.** The rule reads only its own group's contributions of the last four rounds. It never reads the other group or past punishments.
- **Output.** The punishment is limited to 0 to 30 and then cut to a whole number, not rounded: 7.9 becomes 7.
- **Timeouts.** A player who timed out is not punished and is left out of the group mean.
- **No randomness.** The same history always gives the same punishments.

## Good to know

- **Simulation only.** All scores are against simulated participants.
- **Manuscript.** The Main and SI tabs are up to date. Every figure, table and number comes from `results/`; `results/UNITS.md` says which.
- **Data.** Frozen. `docs/data_provenance.md` lists every run and where it is stored.
- **Still open, not blocking the experiment.** The human check of the labels, and Supplementary Fig. 2.
- **More detail.** `docs/handover/details.md`.
