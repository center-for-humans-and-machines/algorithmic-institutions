# Rulebook for labelling punishment rules

PRELIMINARY: drafted from 24 versions of two test runs. The categories are revised on the data of the full runs and approved before any labels are used.

## Task

You label the code of a punishment rule for a public goods game. In the game, players decide each round how much of their 20 points to contribute to their group's pool, and a manager may then deal each player punishment points, which are deducted from that player and from the pool. A rule is a short piece of code that sets `punishment`, one value per player, from the history of the game: `c` holds the contributions of every round so far (`c[..., -1]` is the current round), `valid` says whether a player contributed in time, `in_group` whether a player is in the manager's group, `p` holds the punishments of earlier rounds, and `t` is the current round, counted from 0 to 23. Other names in the code are the rule's parameters.

You are shown one of two things, and the message says which:

- **A rule:** its code and parameters. Name the features the rule contains.
- **A change:** the lines removed from a rule (marked `-`) and the lines added to it (marked `+`). Name the features the change touches: those it adds, removes or alters.

Use only the feature names listed below, written exactly as they appear in bold. Judge only what the code does. The examples are written as simplified pseudocode; the code you see expresses the same things in its own way.

## Label: features

Choose all that apply.

- **fixed standard**: A player is punished for contributing below a level that does not depend on what other players do.
  - Example: `shortfall = max(0, target - contribution)`, with `target` a parameter
  - Example: `punished = contribution <= level`, with `level` a parameter
- **relative standard**: Who is punished depends on the other players' contributions, such as the group's mean, a rank, or being the lowest contributor.
  - Example: `shortfall = max(0, 0.5 * group_mean - contribution)`
  - Example: `punished = contribution == lowest_in_group`
- **graded amount**: The punishment grows with how far the contribution falls below the standard.
  - Example: `punishment = slope * shortfall`
  - Example: `punishment = slope * shortfall ^ curvature`
- **flat amount**: Every punished player receives the same punishment, however far below the standard.
  - Example: `punishment = fine if punished else 0`
  - Example: `punishment = dose if contribution <= level else 0`
- **limit on amount**: The punishment is capped or levels off below the game's own maximum of 30.
  - Example: `punishment = min(slope * shortfall, cap)`
  - Example: `punishment = cap * tanh(k * shortfall / cap)`
- **round dependence**: The punishment depends on the round `t`: it starts or stops at some round, or fades over the game. Withholding punishment in the last round only (`t < 23`) does not count.
  - Example: `punishment = 0 if round >= stop_round`
  - Example: `punishment = slope * shortfall * decay ^ round`
- **switching dependence**: The punishment depends on the rounds at which players may switch groups (after rounds 3, 7, 11, 15 and 19), on players joining or leaving, or on the size of the group. Punishing only members of the manager's own group (`in_group[..., -1]`) does not count.
  - Example: `punishment = 0 unless round in (3, 7, 11, 15)`
  - Example: `punishment = 0 if joined_this_round`
- **history dependence**: The punishment depends on a player's earlier rounds: earlier contributions (`c[..., :-1]`) or earlier punishments (`p`).
  - Example: `punished = contribution <= threshold in each of the last 3 rounds`
  - Example: `punishment = 2 * punishment if punished_last_round`
- **none of these**: None of the features above.
  - Example: `punishment = 0` for every player in every round
  - Example: a change that alters only numbers, such as a parameter's range or a constant

## Tie rules

A rule can have both "fixed standard" and "relative standard", and both "graded amount" and "flat amount", when it combines them. Choose "none of these" only on its own, never together with another feature. For a change, name a feature only if the changed lines add it, remove it or alter how it works; a feature that the rule has and the change leaves alone is not named.

## Answer format

Answer with one JSON object and nothing else, with the key "features" and a list of feature names. For example:

{"features": ["fixed standard", "graded amount", "round dependence"]}
