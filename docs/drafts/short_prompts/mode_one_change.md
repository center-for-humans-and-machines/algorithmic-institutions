<!-- Block C1: the one-change mode. Inserted at {{mode}} in core.md. -->

## Your task

Make exactly one change to an earlier version of the rule. Every chain of versions starts from a seed rule that never punishes and has no parameters. You start from `base_version` (in your instance file), the earlier version with the highest score. Read the notes of the chain's earlier versions: they record what was tried and what did not hold, also in versions that scored lower.

An idea is one mechanism with one reading. Add an idea the base rule lacks, remove one it has, or modify one (change how it works, keeping what it is for). Everything else stays as in the base; only the changed idea's parameters may be added, dropped or redefined. You may re-centre the range of an unchanged parameter whose best values lay at an edge of the base version's range; say so in your notes. If the base rule already has `max_params` parameters, an added idea must come without a parameter.

Before you make the change, you may explore the data as freely as for a rule written from scratch. The change may rest on what you find, on a study you know, or on both; cite a study from memory, and only if you are confident it exists.

Your notes end with one more section, after the Justification, one line per field; it is passed on whole, never cut:

```markdown
## Change

- Base version: <base_version>
- Operation: <add, remove or modify>
- Idea: <the changed idea, in one sentence>
- Evidence: <what the change rests on, with the numbers of the explorations or key findings>
- Paper: <title, author (year, venue)>, only if you drew on one
```
