# Rulebook for labelling punishment rules

PRELIMINARY: drafted from 24 versions of two test runs. The categories are revised on the data of the full runs and approved before any labels are used.

## Task

You read one version of a punishment rule for a public goods game, written by an AI agent. In the game, players decide each round how much of their 20 points to contribute to their group's pool, and a manager may then deal each player punishment points, which are deducted from that player and from the pool. The rule describes how the manager deals punishment. Some versions are first rules, written from scratch; others make one change to an earlier version of the same rule, and then their notes say which version they build on and what changed.

You see the version's notes (what changed, the rule as it stands, and why it should work) and the rule's code. Give labels for each dimension below, using only the category names listed under it, written exactly as they appear in bold. Judge the rule from what the notes and the code say, not from what you think would work.

## Label: rule features

Choose all that apply.

Which features the rule as it stands contains, whatever this version changed.

- **fixed standard**: A player is punished for contributing below a contribution level that does not depend on what other players do.
  - Example: "A player contributing 20, 19 or 18 receives 0", with punishment below 18.
  - Example: `shortfall = max(0, floor - c)`, with `floor` a parameter.
- **relative standard**: Who is punished depends on the other players' contributions, such as the group's mean, a rank, or being the lowest contributor.
  - Example: "a member whose contribution is below half of the group's mean contribution".
  - Example: "the single valid member of its own group with the lowest contribution".
- **graded amount**: The punishment grows with how far the contribution falls below the standard.
  - Example: `punishment = slope * shortfall`.
  - Example: `slope * max(0, target - c)^curvature`.
- **flat amount**: Every punished player receives the same punishment, however far below the standard.
  - Example: "charges `f` points to every contributor with `c < t0`".
  - Example: "is fined `fine` points in each further round of that streak".
- **limit on amount**: The punishment is capped or levels off below the game's own maximum of 30.
  - Example: `min(slope * shortfall, cap)`.
  - Example: `cap * tanh(k * shortfall / cap)`.
- **round dependence**: The punishment depends on the round of the game: it starts or stops at some round, fades over the game, or is withheld in the last rounds.
  - Example: "charges nothing from round `horizon` onwards".
  - Example: `slope * shortfall * ((24 - t) / 24) ** decay`.
- **switching dependence**: The punishment depends on the rounds at which players may switch groups, on players joining or leaving, or on the size of the group. Punishing only the members of the manager's own group does not count.
  - Example: "On rounds 3, 7, 11 and 15 only", the rounds before switch decisions.
  - Example: "only while the group has at least `min_group` members".
- **history dependence**: The punishment depends on a player's earlier rounds: earlier contributions or earlier punishments.
  - Example: "contributed at or below `threshold` for `patience` consecutive rounds".
  - Example: a punishment that rises for a player punished in the round before.
- **none of these**: The rule has none of the features above, for example because it never punishes.
  - Example: a rule whose code sets every punishment to 0.
  - Example: a rule that punishes every player by the same amount in every round.

## Label: changed feature

Choose one.

Which feature the change of this version mainly concerns: the feature it adds, removes, modifies or replaces.

- **first rule**: The version is written from scratch and builds on no earlier version.
  - Example: notes without a section on what changed.
  - Example: a zero-shot rule.
- **first punishment**: The version it builds on never punishes, and this version introduces punishment.
  - Example: "the base never punished. I added one mechanism: ..."
  - Example: "The seed rule never punished."
- **standard**: The change concerns who is punished: the fixed or relative standard.
  - Example: replacing a fixed target by the group's mean.
  - Example: punishing only the lowest contributor where all below the target were punished.
- **amount**: The change concerns how much a punished player receives: graded or flat, or a limit.
  - Example: "it now approaches a per-round ceiling smoothly".
  - Example: replacing a flat fine by a punishment proportional to the shortfall.
- **round**: The change concerns how the punishment depends on the round.
  - Example: adding a round after which nothing is charged.
  - Example: removing a fade over the game.
- **switching**: The change concerns how the punishment depends on switching, joining, leaving or group size.
  - Example: adding a grace period after a player joins.
  - Example: withholding punishment in rounds before a switch decision.
- **history**: The change concerns how the punishment depends on a player's earlier rounds.
  - Example: adding a streak of low contributions as a condition.
  - Example: removing an escalation for repeated low contributions.
- **values only**: The change alters parameter ranges or constants and leaves how the rule works as it was.
  - Example: "re-centred `k` upward from [0.5, 2.5] to [0.8, 3.5]" and nothing else.
  - Example: changing a fixed cap from 12 to 15.

## Tie rules

If two categories of a choose-one dimension fit equally well, choose the one listed first. If the notes describe something that the code does not carry out, label what the code does. Choose "none of these" only on its own, never together with another feature. A rule can have both "fixed standard" and "relative standard", and both "graded amount" and "flat amount", when it combines them.

## References

List every published work that the notes cite, one entry per work, as authors, year and title, as far as the notes give them. Do not add works the notes do not name. If the notes cite no published work, give an empty list.

## Answer format

Answer with one JSON object and nothing else. It has one key per dimension, named as in the headings above, and the key "references". A choose-one dimension takes one category name, a choose-all-that-apply dimension a list of category names, and "references" a list of citations. For example:

{"rule features": ["fixed standard", "graded amount", "round dependence"], "changed feature": "round", "references": ["Surname and Surname, 2000, Title of the work"]}
