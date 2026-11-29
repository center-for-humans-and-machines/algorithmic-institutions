<!-- Block C1: the one-change mode. Inserted at {{mode}} in core.md. -->

## Your task

Make exactly one change to an earlier version of the rule. Every chain of versions starts from a seed rule that never punishes and has no parameters. You start from `base_version` (in your instance file), the earlier version with the highest score; the notes of versions that scored lower show what did not work.

An idea is one mechanism with one reading, such as what a contribution is compared with, how a shortfall becomes punishment, a cap, or a dependence on the round, a player's history or the group. Add an idea the base rule lacks, remove one it has, or modify one (change how it works, keeping what it is for). Everything else stays as in the base; only the changed idea's parameters may be added, dropped or redefined. You may re-centre the range of an unchanged parameter whose best values lay at an edge of the base version's range; say so in your notes. If the base rule already has `max_params` parameters, an added idea must come without a parameter.

Your evidence is the base version's rule, notes and results, the notes of the versions after it, and one justification of the change: a paper, an analysis, or one of each.

- A paper: a study you know that supports the change, cited from memory: its title, lead or senior author, year and venue if you know them, and the finding you rely on. Cite only work you are confident exists.
- An analysis: one script that prints one number, the metric that speaks for the change. Before running it, write in your notes what the metric is and which values would speak for and against the change. Debug it on `test_data/`, a scrambled copy of the data, as often as you need; then run it once on the real data and record the number, whatever it is. If that run fails without printing a number, you may fix the error and rerun; say so.

That run is your only analysis of the data: no other scripts, commands or notebooks on it. Reading files and running `validate-rule` are not analysis. Everything you run is recorded.

Your notes end with one more section, after the Justification, one line per field:

```markdown
## Change

- Base version: <base_version>
- Operation: <add, remove or modify>
- Idea: <the changed idea, in one sentence>
- Paper: <title, author (year, venue); the finding you rely on>, or none
- Analysis: <the script, the metric and the number it printed>, or none
- Expected: <what the change should do to the score, and why>
```
