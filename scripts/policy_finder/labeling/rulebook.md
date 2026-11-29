# Rulebook for labelling punishment rules

PLACEHOLDER: the categories below are provisional and only show the structure. The real categories are set from the data and approved before any labels are used.

## Task

You read one version of a punishment rule for a public goods game, written by an AI agent. In the game, players decide each round how much of their endowment to contribute to a common pool, and a manager may assign punishment points to players, which cost the punished player. The rule describes how the manager assigns punishment. Some versions are first rules, written from scratch; others change one earlier version of the same rule, and then their notes say which version they build on and what changed.

You see the version's notes (what changed, the rule as it stands, and why it should help) and the rule's code. Give one label for each dimension below, using only the category names listed under it, written exactly as they appear in bold. Judge the rule from what the notes and the code say, not from what you think would work.

## Label: change type

Choose one.

What kind of change this version makes to the version it builds on.

- **new idea**: PLACEHOLDER. The version adds a mechanism that its base version did not have.
  - Example: (to be added)
  - Example: (to be added)
- **adjusted idea**: PLACEHOLDER. The version keeps the base version's mechanisms and changes how one of them works.
  - Example: (to be added)
  - Example: (to be added)
- **removed idea**: PLACEHOLDER. The version takes a mechanism out of its base version and adds nothing.
  - Example: (to be added)
  - Example: (to be added)
- **first rule**: PLACEHOLDER. The version is written from scratch and builds on no earlier version.
  - Example: (to be added)
  - Example: (to be added)

## Label: rule features

Choose all that apply.

Which features the rule as it stands contains, whatever this version changed.

- **contribution threshold**: PLACEHOLDER. Punishment depends on whether a contribution falls below some level.
  - Example: (to be added)
  - Example: (to be added)
- **round dependence**: PLACEHOLDER. Punishment depends on the round of the game.
  - Example: (to be added)
  - Example: (to be added)
- **group comparison**: PLACEHOLDER. Punishment depends on how a player compares with the other players.
  - Example: (to be added)
  - Example: (to be added)
- **none of these**: PLACEHOLDER. The rule has none of the features above.
  - Example: (to be added)
  - Example: (to be added)

## Tie rules

If two categories of a choose-one dimension fit equally well, choose the one listed first. If a version describes a change that the code does not carry out, label what the code does. Choose "none of these" only on its own, never together with another feature.

## References

List every published work that the notes cite, one entry per work, as authors, year and title, as far as the notes give them. Do not add works the notes do not name. If the notes cite no published work, give an empty list.

## Answer format

Answer with one JSON object and nothing else. It has one key per dimension, named as in the headings above, and the key "references". A choose-one dimension takes one category name, a choose-all-that-apply dimension a list of category names, and "references" a list of citations. For example:

{"change type": "new idea", "rule features": ["contribution threshold", "round dependence"], "references": ["Surname and Surname, 2000, Title of the work"]}
