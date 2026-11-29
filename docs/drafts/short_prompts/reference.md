<!-- Block D: the technical reference. Not printed in the supplement (or printed as an appendix to it). The export writes the part that applies to the instance to `.claude/policy_finder_reference.md`. A section between `<!-- only: X -->` and `<!-- end -->` is kept only for mode or setting X (one_change, zero_shot, exp1, exp2); everything else goes to every instance. -->

# Technical reference

## Your instance

`.claude/policy_finder.json` holds:

- `name`: your instance; `version`: this version's number; `rule_name`: the name of this version's rule, `<name>` for version 1 and `<name>-v<k>` for version k.
- `min_params`, `max_params`: the fewest and most parameters your rule may declare (equal values mean exactly that many; a `max_params` of null means no upper bound).
- `sobol_points`: the number of points in the sweep's design.
- `python`: the interpreter. Run Python as `PYTHONPATH=src <python> ...`.
<!-- only: exp1 -->
- `setting`: `exp1`.
<!-- end -->
<!-- only: one_change -->
- `mode`: `single_idea`; `base_version`: the earlier version your rule starts from.
<!-- end -->

## What you may write

- `configs/managers/rule_based/<rule_name>.yml`: your rule.
- `notes/policy_finder/<rule_name>.md`: your notes (required).
- `scripts/policy_finder/<name>/`: your analysis, calculations and tests, shared with your instance's other versions.

Everything else is mounted read-only. You have no network and no git history.

## What to read

<!-- only: exp2 -->
- `experiments/2group_8agent_50ep.csv`: the human experiments, one row per player and round. Every game is in it twice with the group labels mirrored; keep one copy per game (deduplicate on `session`, `episode`, `round_number` and `participant_code`).
- `plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/`: the reference sims, `ah` against `zero`, with `per_round.parquet` per round and player.
- `docs/reports/basics.md`: the game's rules in full, the data's columns, the simulation.
<!-- end -->
<!-- only: exp1 -->
- `experiments/pilot_random1_player_round_slim.csv`: the human pilots, one row per player and round; `experiment_name` is `trail_rounds_2` (a human manager) or `random_1` (a rule manager with random parameters).
- `plots/simulation/29_EXP1_reference/`: the reference sims under `zero` and `humanlike`, with `per_round.parquet` per round and player; `contribution` is not meaningful where `contribution_valid` is False.
- `docs/reports/basics_exp1.md`: the game's rules in full, the data's columns, the simulation.
<!-- end -->
- `src/aimanager/`: the simulation, the artificial humans and the rule-based manager: `manager/rule.py` (the rule schema, `load_rule`, `sobol_design`, `validate_rule`), `manager/api_manager.py` (`RuleBasedManager`), `simulation/pool_scores.py` (the score).

## The rule's code

The format, with one parameter (it shows the format only, not a suggestion):

```yaml
params:
  k: {definition: punishment points per point of shortfall from 20, type: float}
sweep_config:
  k: [0.1, 5, log]
constraints: []
code: |
  punishment = k * (20 - c[..., -1])
```

- `c[..., -1]` is this round's contributions, one per player.
- The sweep runs the code on a GPU, with every input and parameter on `c.device`. A tensor you make yourself must be made there too: `th.arange(n, device=c.device)`, or `th.zeros_like(c[..., -1])` and the like. `validate-rule` rejects a tensor constructor without `device=`.
- A parameter may not take the name of an input, `th`, `punishment` or `best`.
- A rule without parameters writes `params: {}` and `sweep_config: {}`; its sweep is then a single point.
- Before the sweep, the code must run without error or NaN at rounds 0, 11 and 23 on every point of the design, and every point must satisfy the constraints.

## Checking the rule

```
PYTHONPATH=src <python> -m aimanager validate-rule configs/managers/rule_based/<rule_name>.yml --min-params <min_params> --max-params <max_params> --sobol-points <sobol_points> --setting <setting>
```

`<setting>` is <!-- only: exp2 -->`exp2`<!-- end --><!-- only: exp1 -->`exp1`<!-- end -->; a null `max_params` is passed as `none`. It checks the schema, draws the sweep's design and runs your code on every point of it. Run it as often as you need.

## Writing the notes

- Start the file with the title and `## Explorations`, nothing more.
- Add each entry at the end of the file (`cat >> <file> <<'EOF'`, or the Edit tool). Never insert text above a heading, and never rewrite the file with a script: a replacement that misses a heading deletes it silently.
- When you have finished exploring, append the remaining sections once, in order.
- Check the headings with `grep -n '^##' notes/policy_finder/<rule_name>.md`. It must print exactly `## Explorations`, `## Key findings`, `## Hypothesis`, `### Justification`<!-- only: one_change --> and `## Change`<!-- end -->, in that order. The acceptance check after you rejects anything else, and the rule is then never tested.

<!-- only: one_change -->
## Earlier versions

Your copy holds every earlier version of your instance: version 1 under `<name>`, version j under `<name>-v<j>`. Their files are read-only, except the shared scripts folder, which you may extend or rework.

- `configs/managers/rule_based/<version>.yml` and `notes/policy_finder/<version>.md`: its rule and notes.
- `plots/simulation/policy_finder/<version>_sweep/`: the simulations of its rule.
  - `sweep.json`: every design point, with its `params` and its score (`pool`, `pool_se` its standard error, `members` the mean group size, or in exp1 the mean number of valid players per round, `n_episodes`).
  - `per_round_p<k>of<N>.parquet` (`per_round.parquet` for a sweep of one part): every point's games per round and player, in the format of the reference sims; `run` names the point (`... managed by <version>_s<index>`, followed by `_vs_ah` in exp2), and `episode` counts from 0 in each file.
  - `landscapes.json`: a smooth surface fitted to the points' scores. Per parameter (`params`): its `range`, `effect` (how far the fitted score moves along it) and `length_scale`; `peak`: where the surface is highest, and `at_edge`, the parameters whose best value sits at an end of their range; `profiles`: the fitted score along each parameter, the others held at the peak; `points`: the fitted score at each design point.
  - `final/`: the surface's peak simulated on fresh seeds with more episodes (`sweep.json`, `per_round.parquet`, plots). It is that version's score.
- Version 1 is the seed rule (`punishment = th.zeros_like(c[..., -1])`, no parameters): its sweep is a single point and its `landscapes.json` holds that point's score, no fitted surface.

## The analysis script

Write it as `scripts/policy_finder/<name>/<rule_name>_analysis.py`. It takes the data root as its one argument and reads every file relative to it. `test_data/` holds a scrambled copy of every data file at the same path below it (`test_data/experiments/...`, `test_data/plots/simulation/...`, the earlier versions' sweeps included): the real columns and structure, a few games, values shuffled. Debug with `<python> <script> test_data`; run it once on the data with `<python> <script> .`.
<!-- end -->

## When you finish

End with a short report: <!-- only: zero_shot -->the hypothesis<!-- end --><!-- only: one_change -->the change (operation, idea, justification)<!-- end -->, each parameter's meaning and range, and the path to your notes.
