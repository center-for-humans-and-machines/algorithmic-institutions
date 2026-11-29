# Open questions for Levin

Decisions the drafts cannot make. Each says what the draft does now. Renumbered on 2026-11-29; the old numbers are in brackets.

1. **The parameter limit.** Zero-shot campaigns allow 1 to 5 parameters, one-change chains 0 to 4 (`iterate_max_params: 4`). The draft writes `min_params` and `max_params` and leaves the numbers to the instance file. For the paper, one limit for both modes (say 4, and at least 1 in zero-shot, since its rule has no seed to remove parameters from) would remove a difference between the arms that is not the mode; the number could then be printed in the text. [was 4]

2. **Zero-shot is version 1 only.** The draft drops the "Earlier versions" section from the zero-shot prompt, since the plan runs zero-shot as independent first rules. If a zero-shot instance can still reach version 2, the reference's "Earlier versions" part has to go to zero-shot instances too (one tag in `reference.md`). [was 6]

3. **Where the technical reference lives.** Proposed: a file the export writes to `{{instance_dir}}/policy_finder_reference.md`, filtered for the instance's mode and setting; the prompt points to it in one sentence ("Read both first"). Risk: an agent that never opens it misses the `validate-rule` command, the write paths and the append-only advice, and fails acceptance more often. Alternative: append the reference to the definition below a marker, so it is always in context and the supplement prints only the part above. Which do you prefer? Either way, a small run per model before the rerun (work package 5) should compare acceptance rates with the current prompts. [was 7]

4. **The exp1 sentence "Punishment costs twice ... so it pays only through the contributions it brings later."** It follows from the rules but may nudge agents toward punishing less. Keep or drop? [was 8]

5. **The start message.** Unchanged: "Design your rule." (version 1) and "Design version k of your rule." (`pipeline.py`). Print it in the supplement with the prompts? [was 10]

6. **The model line of the Claude definitions.** `policy-finder.md` says `model: opus`, `policy-finder-single-idea.md` says `model: claude-opus-5-5`. The open-weight runs do not read it, but a Claude run of the two modes would use different model lines. Make them equal in the build step? [was 11]

7. **The name of the instance folder.** The blocks write `{{instance_dir}}`. Levin wants `.claude/` renamed on the open-weight path; candidate `.policy_finder/`. The handover path keeps `.claude/`. The export, `instance_settings.py`, `check_instance.sh` and `pipeline.py` read the folder by name today. [new]

8. **Does the Hypothesis cap include the Justification?** The draft says yes ("Hypothesis with its Justification at 3,000"), since `### Justification` is a subsection of `## Hypothesis`. Measured Hypothesis sections (about 3,900 characters) may already include it; if the 3,000 were meant for the Hypothesis text alone, the Justification needs its own cap or none. [new]

9. **How the tool budget is enforced.** Neither harness counts tool calls today. Who counts (OpenCode run wrapper, the Claude harness), what the reminder says, and whether a call that fails (a malformed tool call) counts too. [new]

## Decided on 2026-11-29

- **No examples of ideas in the one-change block.** The sentence defining an idea no longer lists what an idea could be (it read: "such as what a contribution is compared with, how a shortfall becomes punishment, a cap, or a dependence on the round, a player's history or the group"), and the seed note's last sentence no longer lists dimensions (`seed_note.md`). Reason: the lists hand the agents the menu of ideas, which the analysis of what agents come up with must not contain; the runs of 28 and 29 November had the longer list of the current definitions.
- **No suggested questions in the setting blocks** (old question 5, decided the same day): the sentence "Questions worth asking include …" is removed from both settings, for both modes. It was in the handover prompts; it pointed agents at timing, switching and the human managers.
- **Free exploration in both modes** (old question 1). A one-change agent may explore the data as freely as a zero-shot agent before its one change; the paper-or-one-analysis rule, `test_data/` and the one-run limit are gone. The modes differ only in the task.
- **The justification fields** (old question 2). `## Change` keeps Base version, Operation, Idea, Evidence (with pointers to exploration or finding numbers) and an optional Paper; Analysis, Claim, Justification and Expected are dropped.
- **The required headings** (old question 3). Both modes keep `## Explorations`, `## Key findings`, `## Hypothesis` and `### Justification`; no merge.
- **Notes record what did not hold.** One sentence in the core: the next version reads these notes.
- **Length caps on what is passed on.** Explorations 6,000, Key findings 2,500, Hypothesis 3,000 characters, cut with a marker in the export; Change never cut; the full note kept; length never a reason for rejection.
- **A budget of 100 tool calls per session**, the same for both modes and every model, with a reminder at 10 left; a session ended at the limit is judged by the template and the rule only.
- **The instance folder is renamed on the open-weight path** (its name is open, question 7 above); the blocks write `{{instance_dir}}`.
- **What an idea is** (old question 9): settled by the first decision above, no examples at all.
- **The one-group sentence on the double cost of punishment stays undecided** (question 4 above); it remains in `setting_exp1.md`.

- **The one-group block states the cost of punishment as a fact only** (decided 2026-11-29): "Punishment costs twice: it is deducted from the punished player's payoff and from the pool." The clause "so it pays only through the contributions it brings later" is removed.
- **The instance folder is not hidden** in the open-weight version (Levin, 2026-11-29: "should the folder really be hidden?"); the name is still to be confirmed (candidate `policy_finder/`).
