# Which kinds of ideas the single-idea policy finders implemented

A first, illustrative pass: every change made by an agent in the single-idea campaigns is coded by hand into one of eight kinds of idea, so a manuscript figure can show a stacked bar per generation. This is not a methods paper; the scheme is simple and every label carries a one-line justification so it can be checked.

## Data

| Model | Setting | Chains | Generations | Versions coded (v2 and later) |
|---|---|---|---|---|
| DeepSeek-V4.1 (high) | exp2: two groups of 4, switching | 20 | 2-21 | 393 |
| DeepSeek-V4.1 (high) | exp1: one group of 4 | 20 | 2-21 | 396 |
| GLM-5.3 (high, c10x10) | exp2 | 10 | 2-11 | 97 |
| GLM-5.3 (high, c10x10) | exp1 | 10 | 2-11 | 98 |

The notes (`notes/policy_finder/<chain>-v<N>.md`) and rules were copied read-only from the chain folders of `pf_runs_single_dsv41h` and `pf_runs_single_glm53h_c10x10` on DAIS; only notes whose name starts with the chain's own name were kept. Versions that were started but have no note in the chain folder (no final, 2 to 6 per campaign) are not coded. Scores are the re-evaluated pools/payoffs of `reevaluate/dais-single-{exp2,exp1}/versions.tsv`. The number of chains drops in the last generations because a campaign stops once 75% of its chains have finished. Hy4 (`pf_runs_single_hy4_c5x10`) is left out: it is still running (5 to 10 notes per chain so far) and has no re-evaluation yet.

## Method

For each version I took the `## Change` section of its note (Base version, Operation, Idea, Paper) and listed the parameters it added or dropped against its base rule. I read a spread of notes (chains 1 and 8 of DeepSeek exp2 in full, a GLM exp2 and exp1 chain and a DeepSeek exp1 chain) and fixed eight mutually exclusive categories, with a precedence order and tie-break notes, before coding. I then coded every version into one primary category (and where useful one secondary) from its Operation and Idea line, reading the full Change section where the line was ambiguous, and wrote a one-line justification per version. DeepSeek exp2 and both GLM campaigns were coded by me; DeepSeek exp1 was coded by a forked copy of me working from the same scheme, and its five hardest cases were turned into the last three tie-break notes. No external model API was used. A change counts as a new best when its re-evaluated score is above that of every earlier version of its chain (the seed included).

Agreement check: a fresh subagent, given only the scheme and the Change sections of 40 randomly drawn versions (seed 20261129, FIRST excluded because it is mechanical, base-version line removed), coded them blind to my labels.

## The category scheme

Precedence when a change touches several: First > Simplify > Switching > Player history > the rest (by the mechanism changed).

| Code | Category | Definition | Two real examples |
|---|---|---|---|
| FIRST | First punishment rule | The base is the seed that never punishes; the change introduces punishment at all. Assigned mechanically. | DeepSeek exp2 chain 1 v2: "punish each member in proportion to how far their current contribution falls short of a fixed target"; GLM exp1 chain 5 v2: "k · max(0, T − c_now)" |
| REF | Reference standard | What a contribution is compared with: a fixed target, the group or peer mean or median, leave-one-out norms, ratchets, blends of rounds, a target that moves over the game, a band that moves the standard, exempting players at or above the peer mean. | DeepSeek exp2 1/v19: peer mean replaced by the leave-one-out peer median; GLM exp2 4/v6: the bar becomes the highest group mean reached so far (a ratchet) |
| SIZE | Charge size and shape | How a shortfall becomes points: rate, linear vs convex or concave maps, deadbands in the mapping, per-player caps, group budgets. | DeepSeek exp2 1/v11: linear to quadratic charge; DeepSeek exp2 8/v12: per-player cap replaced by a group budget as a share of the pool |
| TIME | Timing over the game | Strength or on/off as a function of the round, not tied to switch rounds: end-game fade or cutoff, front-loading, opening grace, campaign length. | DeepSeek exp2 7/v8-v17: the end-game exemption extended one round at a time from the final round to the last twelve; GLM exp1 4/v10: a three-round opening plateau before the wind-down |
| HIST | Player history | The charge depends on the player's own past: repeat-offender escalation, a warning for a first lapse, cooldown after punishment, credit for improvement, a lifetime punishment budget, the player's own trailing or best contribution. | DeepSeek exp2 8/v15: one-round warning on a first shortfall after a compliant round; GLM exp1 7/v6: a player punished for omega rounds without improving is written off |
| SELECT | Selection and group state | Who among the players is punished and under which group condition: only the k worst, the lowest share, multipliers by rank or position in the group, stop once the group mean reaches a level. | DeepSeek exp2 8/v11: punish only the two largest shortfalls; GLM exp1 8/v4: punishment stops once the group's contributions plateau |
| SWITCH | Switching and group composition (exp2 only) | Anything acting on the switch-decision rounds, the switching cycle, newcomers and leavers, group size, or the other group and its manager. | DeepSeek exp2 8/v7: zero punishment in the five switch-decision rounds; DeepSeek exp2 6/v20: punish more when the rival manager punished harder last round |
| SIMPLIFY | Simplify or remove | Removes an idea, or only fixes, drops or re-ranges swept parameters without a new form. | DeepSeek exp2 1/v20: remove the peer-norm comparison; GLM exp2 3/v9: fix the swept target at 11.2 |

The full scheme with all tie-break notes as used by the coders is reproduced at the end.

## Agreement

| Check | Result |
|---|---|
| Versions re-coded blind | 40 |
| Same primary code | 39 (97.5%) |
| Cohen's kappa, primary | 0.97 |
| Primary of one matches primary or secondary of the other | 40 (100%) |

The one disagreement: GLM exp1 chain 6 v10, a price `k * (shortfall / mean shortfall)^(beta-1)` that spreads the round's total dose across players. I coded SIZE (how a shortfall becomes points); the blind coder coded SELECT with secondary SIZE (position relative to the group). The agreement is high partly because both coders are the same model family reading the same, fairly detailed tie-break notes, and because the agents' own Change sections already name the mechanism they touch ("what a contribution is compared with", "how a shortfall becomes punishment points"). A human re-code of a sample is the natural next check.

## Findings

Share of versions per category by phase (columns in %, `n` versions, `nb%` share of the category's versions that became the chain's new best):

DeepSeek-V4.1, exp2

| Category | gen 2 | 3-6 | 7-11 | 12-21 | all | n | nb% |
|---|---|---|---|---|---|---|---|
| First rule | 100 | 2 | 0 | 0 | 6 | 22 | 91 |
| Reference standard | 0 | 22 | 12 | 18 | 17 | 65 | 43 |
| Charge size and shape | 0 | 16 | 24 | 13 | 16 | 62 | 27 |
| Timing over the game | 0 | 25 | 16 | 15 | 16 | 64 | 66 |
| Player history | 0 | 9 | 17 | 18 | 15 | 58 | 33 |
| Selection and group state | 0 | 8 | 4 | 3 | 4 | 16 | 19 |
| Switching and group composition | 0 | 16 | 25 | 30 | 24 | 96 | 42 |
| Simplify or remove | 0 | 1 | 2 | 4 | 3 | 10 | 20 |

DeepSeek-V4.1, exp1

| Category | gen 2 | 3-6 | 7-11 | 12-21 | all | n | nb% |
|---|---|---|---|---|---|---|---|
| First rule | 100 | 9 | 0 | 0 | 7 | 27 | 74 |
| Reference standard | 0 | 19 | 23 | 17 | 18 | 71 | 25 |
| Charge size and shape | 0 | 25 | 16 | 22 | 20 | 80 | 45 |
| Timing over the game | 0 | 31 | 10 | 15 | 16 | 64 | 52 |
| Player history | 0 | 8 | 31 | 28 | 23 | 92 | 18 |
| Selection and group state | 0 | 8 | 11 | 14 | 11 | 44 | 18 |
| Simplify or remove | 0 | 1 | 9 | 4 | 5 | 18 | 39 |

GLM-5.3 (10 generations)

| Category | exp2 3-6 | exp2 7-11 | exp2 n | exp2 nb% | exp1 3-6 | exp1 7-11 | exp1 n | exp1 nb% |
|---|---|---|---|---|---|---|---|---|
| Reference standard | 12 | 6 | 8 | 25 | 8 | 10 | 8 | 50 |
| Charge size and shape | 8 | 17 | 11 | 18 | 18 | 17 | 15 | 27 |
| Timing over the game | 25 | 13 | 16 | 75 | 45 | 31 | 33 | 61 |
| Player history | 12 | 21 | 15 | 33 | 20 | 25 | 20 | 20 |
| Selection and group state | 0 | 0 | 0 | - | 5 | 8 | 6 | 17 |
| Switching and group composition | 40 | 19 | 25 | 40 | - | - | - | - |
| Simplify or remove | 2 | 23 | 12 | 33 | 5 | 8 | 6 | 50 |

(Generation 2 is 100% First rule in every campaign.)

1. **Early timing, late switching and history.** After the first rule, the agents' second move is most often a timing idea, usually an end-game fade or cutoff: 25% of DeepSeek exp2 changes in generations 3-6 (generation 3 alone: 7 of 20), 45% of GLM exp1 changes in generations 3-6 (generation 3: 10 of 10). In exp2 the share of switching ideas grows from 16% (gen 3-6) to 30% (gen 12-21) for DeepSeek, and player-history ideas grow from 9% to 18% (exp2) and from 8% to 28-31% (exp1). Late chains are dominated by refinements of switch-round relief, newcomer grace and repeat-offender ladders.
2. **Timing ideas pay off most often.** In all four campaigns timing changes have the highest new-best rate: 66% (DeepSeek exp2), 52% (DeepSeek exp1), 75% (GLM exp2), 61% (GLM exp1), against an overall 32-41% for non-first changes. This is not only because timing ideas come early, when gains are easier: weighting each version by the new-best rate of its generation band (3-6, 7-11, 12-21) gives an expected 38-44% for timing changes in every campaign. Player-history and selection ideas are below their expected rate everywhere (history 18-33% observed vs 28-39% expected; selection 17-19% vs 30-44%). Switching ideas in exp2 sit at about their expected rate (42% vs 39% DeepSeek, 40% vs 44% GLM).
3. **The setting shapes the ideas.** With switching available, a quarter of all changes target it (24% DeepSeek, 25% GLM), mostly at the expense of player-history and selection ideas: in exp1, where switching does not exist, DeepSeek turns to player history (23% of all changes) and selection (11%).
4. **DeepSeek and GLM differ mainly in how they modify.** GLM simplifies far more often (12% of exp2 changes and 23% in generations 7-11, vs 3% for DeepSeek exp2), typically by fixing a swept parameter at its fitted best or removing a dial; its changes are more often additions (41% add vs 30% for DeepSeek, which modifies 67% of the time). GLM's exp1 chains spend a third of all changes on timing (34% vs 16% for DeepSeek exp1) and almost none on reference standards (8% vs 18%).

## Features contained in the rules

The categories above describe the change made at a generation (an event). For the second version of the panel, `policy_finder_idea_clustering/rule_features.tsv` records, for every version including the seeds, which features its rule contains (a state): 0/1 columns REF, SIZE, TIME, HIST, SELECT, SWITCH and REF_FIXED. SIMPLIFY is not a feature. The table also has the recorded and re-evaluated scores and `is_chain_best_so_far_recorded`. `chain_best_by_generation.tsv` gives, per chain and generation, the best version so far by recorded score (the selection the search itself used) with its features.

Feature definitions. A rule contains:
- REF when its reference is more than a fixed constant: a peer mean, median or best, ratchets, blends with earlier rounds, a target that moves over the rounds, or an exemption at or above the peer mean. REF_FIXED is 1 - REF for every punishing rule (the seed has no reference), and the validation found no rule without a reference.
- SIZE when the charge is not plain linear in the shortfall: convex or concave maps, per-player caps, group budgets, base rates, minimum charges, or a deadband the agent wrote into the mapping. A constant tolerance subtracted from the reference ("mean minus a tolerance") is counted as REF, not SIZE, as in the change scheme. Both forms are the same arithmetic, so a few rules are SIZE only because of how the agent framed them.
- TIME when the charge depends on the round outside the switch-decision schedule: fades, cutoffs, front-loading, opening grace, a final-round zero, or a target that moves with the round.
- HIST when the charge depends on the player's own earlier contributions or punishments.
- SELECT when it has only-the-k-worst or rank rules, multipliers by the player's position in the group, or gates and multipliers on the group's state.
- SWITCH when it depends on the switch-decision rounds or cycle, newcomers or tenure, group size, or the other group or manager. This is always 0 in exp1.

Method: ancestry plus corrections. Each version inherits its base's features and gains its change's primary category. Its own rule was the source in these cases:
- The seed-based first rules: each was read and set directly.
- Removals and simplifications: the removed feature was dropped.
- Modifications that replace a component of one category with another: the old feature was dropped. For example, switch-round relief replaced by an end-game taper drops SWITCH.
- Secondary codes that add a second feature, such as a moving target that also adds TIME.

To find the events to correct, crude regular-expression detectors on the rule code were run for each column (for example TIME: the code uses `t`; HIST: it reads `p` or earlier rounds of `c`). Every version where ancestry and detector started to disagree was read and settled by hand. The detectors are not used as the answer: they confuse switch-round tests with timing and previous-round peer means with history. DeepSeek exp1 was done by a forked copy of me with the same procedure.

As a check, a stratified random sample of 40 versions per campaign group was drawn (DeepSeek exp2, DeepSeek exp1, both GLM campaigns together; about a third each from early, middle and late generations). All six columns were judged from the rule's `code:` block before looking at the ancestry values.

| Sample (40 versions each) | REF | SIZE | TIME | HIST | SELECT | SWITCH | Cells wrong |
|---|---|---|---|---|---|---|---|
| DeepSeek exp2 | 0 | 1 | 0 | 0 | 0 | 1 | 2 of 240 |
| DeepSeek exp1 | 2 | 4 | 0 | 0 | 1 | 0 | 7 of 240 |
| GLM exp2 and exp1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 of 240 |

All errors were fixed, and where a pattern lay behind them, along their whole lineage:
- DeepSeek exp2: a change back from quadratic to linear charge that should drop SIZE; a "portable history" change, labelled switching, whose code has no switch dependence.
- DeepSeek exp1: tolerance offsets counted as SIZE in one chain; rank-based forgiveness replaced in one chain without dropping SELECT; two references that went back to fixed.

The check rows match the corrected table. Each version's base equals the best earlier version by recorded score in all 984 cases, which confirms the chain-best table.

Share of chains whose final best rule (by recorded score) contains each feature, and share of chains in which some rule ever contained it:

| Campaign | REF | SIZE | TIME | HIST | SELECT | SWITCH |
|---|---|---|---|---|---|---|
| DeepSeek exp2, final best (20 chains) | 85% | 70% | 95% | 40% | 5% | 80% |
| DeepSeek exp2, ever tried | 100% | 100% | 100% | 100% | 50% | 100% |
| DeepSeek exp1, final best (20) | 45% | 85% | 100% | 35% | 15% | - |
| DeepSeek exp1, ever tried | 95% | 100% | 100% | 100% | 85% | - |
| GLM exp2, final best (10) | 70% | 10% | 100% | 50% | 0% | 80% |
| GLM exp2, ever tried | 90% | 70% | 100% | 90% | 0% | 100% |
| GLM exp1, final best (10) | 40% | 30% | 100% | 20% | 10% | - |
| GLM exp1, ever tried | 60% | 100% | 100% | 90% | 50% | - |

1. **Every final rule has a timing component.** 95-100% of the final best rules contain one, nearly always an end-game fade or cutoff, often with front-loading. In exp2, most final rules also compare with a group-relative standard and react to switching: REF 85% and SWITCH 80% for DeepSeek, 70% and 80% for GLM.
2. **Tried and dropped: player history and selection.** Every DeepSeek chain tried a history-dependent rule at some point, but only 35-40% of final best rules keep one. Selection and group-state rules were tried in 50% (exp2) and 85% (exp1) of DeepSeek chains and survive in 5% and 15%. This is the state-level counterpart of the low new-best rates of these change categories.
3. **The settings and models differ in the reference and the charge shape.** In exp1 about half of final rules keep a fixed target (REF_FIXED 55% DeepSeek, 60% GLM), against 15% (DeepSeek) and 30% (GLM) in exp2. DeepSeek's final rules mostly have a non-linear or capped charge (70-85%); GLM's mostly do not (10-30%), although every GLM exp1 chain tried one.

## Figures

`scripts/data_analysis/policy_finder_idea_clustering.py` draws from `policy_finder_idea_clustering/coded_versions.tsv` into `plots/data_analysis/policy_finder_idea_clustering/`:

- `ideas_deepseek_exp2.{png,pdf}`: the main figure, counts (top) and shares (bottom) per generation, with the number of chains on top of each bar.
- `ideas_all.{png,pdf}`: the shares for all four model/setting combinations as small multiples.
- `new_best_by_category.{png,pdf}`: per category, the share of versions that became their chain's new best.
- `features_deepseek_exp2.{png,pdf}` (and `features_deepseek_exp1`, `features_glm_exp2`, `features_glm_exp1`): the share of chains whose rule contains each feature against the number of changes made. The left panel shows the chain's best rule so far by recorded score; the right panel shows the rule that change produced. One line per feature with direct labels. The share is over the chains still running, and their number is printed where it drops.

## What is not done

- No human coding; the agreement number is model-vs-model and likely optimistic.
- One primary category per change; a few changes touch two mechanisms (the secondary code records these, but the figures use only the primary).
- "New best" uses the re-evaluated scores without a significance test; their standard errors are about 0.25-0.3 pool points, so a small gain may be noise. The new-best rates are also not adjusted for how good the base already was, beyond the generation-band comparison above.
- Hy4 is not included (still running, no re-evaluation). Kimi and other campaigns were not part of this pass.
- The size of each gain is not used; a category can win often but by little.

## Scheme as given to the coders

- FIRST: the base is the never-punishing seed (version 1); the change introduces punishment at all, whatever its form.
- REF: what a contribution is compared with: a fixed target, the group or peer mean/median, leave-one-out norms, ratchets or blends of current and previous rounds' norms, tolerance bands below the standard, a target that moves over the rounds.
- SIZE: how a shortfall becomes punishment points: rate, linear vs convex/concave/progressive maps, thresholds in the mapping, per-player caps, group-level budgets or pool-relative limits, scaling the charge by something that is not the round, the player's history or switching.
- TIME: strength or on/off of punishment as a function of the round, unrelated to switch decisions: end-game fade or cutoff, front-loading, opening grace rounds, a campaign of fixed length, pulses or ramps of strength.
- HIST: the charge depends on the player's own past: repeat-offender escalation, warnings or forgiveness for a first offence, cooldown after punishment, discounted offence records, the player's own trend or own best contribution, judging the player's own trailing mean instead of the current contribution, response to past punishment.
- SELECT: who among the players is punished and under which group-level condition: only the k largest shortfalls or the lowest contributors, ranks, exemptions (e.g. timed-out or top contributors), punishing only while the group mean is below a level or stopping once it is reached, conditions on the group's dispersion.
- SWITCH: anything tied to the switch decisions or membership: relief or pulses around the switch-decision rounds, grace for newcomers, joiners and leavers, group size, the other group or its manager.
- SIMPLIFY: removes an idea, or keeps a mechanism's form and only fixes a swept parameter to a constant, drops a parameter, or re-ranges sweeps.

Tie-break notes:

- SIMPLIFY only when the change removes an idea or drops/fixes swept parameters or re-ranges sweeps without a new form. Moving a hard-coded value inside a mechanism (e.g. an end cutoff from round 20 to 16) is a change of that mechanism (here TIME). Turning a fixed constant into a swept parameter, or re-ranging a sweep, with no new form, is SIMPLIFY.
- SWITCH when the change acts on the switch-decision rounds, the switching cycle, membership (newcomers, leavers, tenure) or group size. A whole-game schedule that only uses a switch round as a landmark (e.g. stop punishing after the last decision) is TIME, secondary SWITCH.
- A standard from the player's own past contributions is HIST when the change is about the player's own trajectory, REF when the own-past value is one term blended into a group standard.
- Exempting players at or above the peer mean is REF; picking only the k worst is SELECT.
- A tolerance band that moves the standard ("group mean minus a tolerance") is REF; a deadband in the shortfall-to-points mapping ("the first point of shortfall is free") is SIZE.
- Conditions on the group's current state, and multipliers by the group's state or the player's position in the group (rank, distance to the group mean), are SELECT.
- A cap on the punishment a player has received over the game so far is HIST; a cap on one round's charge is SIZE.
