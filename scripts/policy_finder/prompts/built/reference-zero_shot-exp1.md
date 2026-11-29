# Technical reference

## Your instance

`policy_finder/policy_finder.json` holds:

- `name`: your instance; `version`: this version's number; `rule_name`: the name of this version's rule, `<name>` for version 1 and `<name>-v<k>` for version k.
- `min_params`, `max_params`: 0 and 5, the fewest and most parameters your rule may declare.
- `sobol_points`: the number of points in the sweep's design.
- `python`: the interpreter. Run Python as `PYTHONPATH=src <python> ...`.
- `setting`: `exp1`, the game.

## What you may write

The three paths in the prompt; `scripts/policy_finder/<name>/` is shared with your instance's other versions. Everything else is mounted read-only. You have no network and no git history.

## What to read

- `experiments/pilot_random1_player_round_slim.csv`: the human pilots, one row per player and round; `experiment_name` is `trail_rounds_2` (a human manager) or `random_1` (a rule manager with random parameters).
- `plots/simulation/29_EXP1_reference/`: the reference sims under `zero` and `humanlike`, with `per_round.parquet` per round and player; `contribution` is not meaningful where `contribution_valid` is False.
- `docs/reports/basics_exp1.md`: the game's rules in full, the data's columns, the simulation.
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

The command is in the prompt. It checks the schema, draws the sweep's design and runs your code on every point of it. Run it as often as you need.

## Writing the notes

- Start the file with the title and `## Explorations`, nothing more.
- Add each entry at the end of the file (`cat >> <file> <<'EOF'`, or the edit tool). Never insert text above a heading, and never rewrite the file with a script: a replacement that misses a heading deletes it silently.
- When you have finished exploring, append the remaining sections once, in order.
- Check the headings with `grep -n '^##' notes/policy_finder/<rule_name>.md`. It must show `## Explorations`, `## Findings`, `## Rule`, `## Rationale` and `## References`, in that order. The acceptance check after you rejects notes without them, and the rule is then never tested.

## When you finish

End with a short report: what the rule does, each parameter's meaning and range, and the path to your notes.
