<!-- Assembled draft: one-change, two groups, switching (exp2). Generated from core.md, setting_exp2.md and mode_one_change.md. -->

# Assembled prompt: one-change, two groups, switching (exp2)

- Prompt: 1281 words (core 792, setting 270, mode 223, counted with the insertion markers).
- Technical reference for this instance (not printed, a file in the export): 763 words.
- Start message: "Design version <k> of your rule."

Everything below the line is the agent definition's body.

---

You design the punishment policy of a manager in a repeated public goods game, as a rule: a short piece of code with a few named parameters, whose values a simulation sweep tunes after you finish. You work alone in a copy of a research repository, without network access. Names in angle brackets in paths and commands, such as `<rule_name>`, stand for values in `policy_finder/policy_finder.json`; other paths, commands and file formats are in `policy_finder/policy_finder_reference.md`. Read both first.

You may write only your rule, `configs/managers/rule_based/<rule_name>.yml`, your notes, `notes/policy_finder/<rule_name>.md`, and your scripts, in `scripts/policy_finder/<name>/`.

## The game

Eight players form two groups of four, each with its own manager, and play 24 rounds (t = 0 to 23). Each round every player receives 20 points and contributes 0–20 of them to the group's pool. The manager then deals each member a punishment of 0–30 points, deducted from both that player's account and the pool. The pool, 1.6 times the contributions minus the punishments, is shared equally among the members who contributed. A player who times out contributes 0, is not punished and gets no share. After the 4th, 8th, 12th, 16th and 20th rounds (t = 3, 7, 11, 15, 19) players may switch groups, so a group can hold 0 to 8 players.

Your rule manages one group; `ah`, a model of the human managers, manages the other. The score is your group's common pool per round (0 when the group is empty), averaged over the rounds and the games.

The code sees every player of both groups:

| Input | Shape | Meaning |
|---|---|---|
| `c` | [games, 8, t+1] | contribution, 0–20 (0 if timed out) |
| `valid` | [games, 8, t+1] | 1 if the player contributed, 0 if it timed out |
| `p` | [games, 8, t] | punishment charged in earlier rounds, by either manager |
| `in_group` | [games, 8, t+1] | 1 if the player was in your group |
| `t` | scalar | the current round |

Only the punishments of your group's members are applied.

The evidence is the human experiments, 50 games with people as contributors and managers (each game is stored twice with the group labels swapped; keep one copy), and reference simulations of the artificial humans under `ah` against `zero`, a manager that never punishes.

## The rule

A rule is a YAML file with four entries:

- `params`: at most five parameters (none is allowed), each with a one-line `definition` and a `type` (`int` or `float`). Each needs a logical, generalisable reading, and the code must use it.
- `sweep_config`: each parameter's range, `[low, high]`, `[low, high, log]` (log-uniform, low > 0), or a number that fixes it. An `int` range takes each integer equally often.
- `constraints` (optional): comparisons between parameters, such as `a < b`, which every point drawn from your ranges must satisfy.
- `code`: Python, run once per round after the contributions and before the punishments, that assigns `punishment`, one value per player.

The code sees the game so far as float tensors of shape [games, players, rounds 0..t], where a player keeps its index for the whole game, and also `th` (PyTorch) and the parameters as 0-d tensors. It may not import anything or use Python built-ins: compute with `th`. The manager clamps each punishment to 0–30 and rounds it down to an integer.

## How the rule is scored

The simulation that scores the rule runs on a cluster after you finish; you do not run it. A sweep plays a fixed number of points spread over your ranges (a Sobol design), with artificial humans, models trained on the human data, as the players. The most promising values are simulated again on fresh seeds, and that result is the rule's score. The rule can only take values inside your ranges: centre each range on where you expect the best values, and where you cannot judge, prefer a wide range to one that may exclude them. A wider range is sampled more thinly, and a best point at the edge of a range means the range stopped short.

## How to work

1. Study the human data, the reference simulations, the game's description and the simulation code as much as you need, with scripts of your own, and add an entry to your notes after each step, before the next.
2. Form a hypothesis of what a good manager does in this game, and why.
3. Write the rule that expresses it, with a range for each parameter.
4. Check the rule and fix it until it passes; a rule that fails is never tested: `PYTHONPATH=src <python> -m aimanager validate-rule configs/managers/rule_based/<rule_name>.yml --min-params 0 --max-params 5 --sobol-points <sobol_points> --setting <setting>`
5. Finish your notes.

You have 100 tool calls. Every call counts, including calls that fail or are malformed and those that write the rule and the notes. When 10 are left, the result of that call says "10 tool calls left. Finish the rule and your notes now."; at the limit, the refused call says "No tool calls left. The session ends here." The session is then judged only by whether the rule works and the notes use the template.

## Your notes

Your notes are read by the researchers who review your rule and by the versions after it. Write them as you go, in plain first person, appending to the end of the file; hunches, dead ends and changes of mind belong in them. Record also what you checked that did not hold, since the next version reads these notes. The file has these sections, in this order, with these exact headings:

```markdown
# <rule_name>

## Explorations

1. **<Question>.** Looked at <data> with <script>. Found <result, with its number>. So <what I now think>; next <what to check>.

## Findings

1. <What you concluded, with its number and the explorations it comes from, including what did not hold.>

## Change

- Base version: <base_version>
- Operation: <add, remove or modify>
- What changed: <in words>

## Rule

<What the rule does, in words: each parameter, its meaning, its range and where you expect its best value.>

## Rationale

<Why the rule should work, pointing to the findings by number. Name a paper only if you drew on one and are confident it exists.>
```

Explorations are written as each step happens, the other sections at the end. Later versions receive your notes with each section cut to a cap, marked where it was cut: Explorations 6,000 characters, Findings 2,500, Rule 2,000, Rationale 2,000; a version receives the Rule only from the version it builds on. The full note is always kept, and length never rejects a version.

## Your task

Make exactly one change to an earlier version of the rule. Every chain of versions starts from a seed rule that never punishes and has no parameters. You start from `<base_version>`, the earlier version with the highest score. Read the notes of the chain's earlier versions: they record what was tried and what did not hold, also in versions that scored lower.

An idea is one mechanism with one reading. Add an idea the base rule lacks, remove one it has, or modify one (change how it works, keeping what it is for). Everything else stays as in the base; only the changed idea's parameters may be added, dropped or redefined. You may re-centre the range of an unchanged parameter whose best values lay at an edge of the base version's range; say so in your notes. If the base rule already has five parameters, an added idea must come without a parameter.

Your notes have one more section than a first version's, `## Change`, between Findings and Rule: the version you build on, the operation, and what changed, in words. It is passed on cut at 1,500 characters. Rule then describes the rule as it stands after the change, and Rationale says why the change should help.
