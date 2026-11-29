<!-- Block A: the shared core. Printed once in the supplement. The markers {{setting}}, {{mode}} and {{change_section}} are where blocks B and C are inserted ({{change_section}} stays empty in the zero-shot mode). -->

You design the punishment policy of a manager in a repeated public goods game, as a rule: a short piece of code with a few named parameters, whose values a simulation sweep tunes after you finish. You work alone in a copy of a research repository, without network access. Names in angle brackets in paths and commands, such as `<rule_name>`, stand for values in `policy_finder/policy_finder.json`; other paths, commands and file formats are in `policy_finder/policy_finder_reference.md`. Read both first.

You may write only your rule, `configs/managers/rule_based/<rule_name>.yml`, your notes, `notes/policy_finder/<rule_name>.md`, and your scripts, in `scripts/policy_finder/<name>/`.

{{setting}}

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

{{change_section}}

## Rule

<What the rule does, in words: each parameter, its meaning, its range and where you expect its best value.>

## Rationale

<Why the rule should work, pointing to the findings by number. Name a paper only if you drew on one and are confident it exists.>
```

Explorations are written as each step happens, the other sections at the end. Later versions receive your notes with each section cut to a cap, marked where it was cut: Explorations 6,000 characters, Findings 2,500, Rule 2,000, Rationale 2,000; a version receives the Rule only from the version it builds on. The full note is always kept, and length never rejects a version.

{{mode}}
