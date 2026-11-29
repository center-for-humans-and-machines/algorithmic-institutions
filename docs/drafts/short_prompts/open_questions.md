# Open questions for Levin

Decisions the drafts cannot make. Each says what the draft does now.

1. **Does the zero-shot agent keep studying the data?** The draft keeps it: "You may study the human data, the reference simulations, the game's description and the simulation code as much as you need, with scripts of your own." The one-change agent instead reads the base version and may run one analysis, once. So the comparison is "a rule from scratch with free exploration" against "one change with at most one analysis". Alternatives: give the zero-shot agent the same analysis budget (one script, one run), or no data at all (a truly zero-shot rule from the game's description). Each changes what the paper's contrast means.

2. **Does a paper stay a field, and is a justification still required?** Acceptance no longer checks it (plan: "hard facts only"). The draft still asks for "a paper, an analysis, or one of each" and keeps `- Paper:` and `- Analysis:` in the template, so the justification can be analysed afterwards. If you drop the requirement, the mode block loses its paper and analysis paragraphs (about 150 words) and the one-analysis rule needs restating on its own.

3. **The notes template.** The draft keeps the four headings of both modes (`## Explorations`, `## Key findings`, `## Hypothesis`, `### Justification`), as `check_instance.sh` checks them now, and for one-change `## Change` with six fields: Base version, Operation, Idea, Paper, Analysis, Expected. Dropped: `- Justification:` (paper, analysis or both: implied by which of Paper and Analysis is filled) and `- Claim:` (merged into Paper as "the finding you rely on"). The slim template passes the current `change_note.py`. Questions: keep `- Expected:` (not checked; it records the agent's prediction)? Merge `## Key findings` into `## Hypothesis` (one heading fewer, but `check_instance.sh` and `change_note.HEADINGS` would change)?

4. **The parameter limit.** Zero-shot campaigns allow 1 to 5 parameters, one-change chains 0 to 4 (`iterate_max_params: 4`). The draft writes `min_params` and `max_params` and leaves the numbers to the instance file. For the paper, one limit for both modes (say 4, and at least 1 in zero-shot, since its rule has no seed to remove parameters from) would remove a difference between the arms that is not the mode; the number could then be printed in the text.

5. **The "Questions worth asking" sentence in each setting block.** It steers exploration (exp2: switches and leaving; exp1: the end of the game, timeouts, the cost of punishment) and comes from the current zero-shot definitions. It is in the setting block so that both modes see it. Keep it there, move it to the zero-shot block (then the mode blocks differ by more than the task), or drop it?

6. **Zero-shot is version 1 only.** The draft drops the "Earlier versions" section from the zero-shot prompt, since the plan runs zero-shot as independent first rules. If a zero-shot instance can still reach version 2, the reference's "Earlier versions" part has to go to zero-shot instances too (one tag in `reference.md`).

7. **Where the technical reference lives.** Proposed: a file the export writes to `.claude/policy_finder_reference.md`, filtered for the instance's mode and setting; the prompt points to it in one sentence ("Read both first"). Risk: an agent that never opens it misses the `validate-rule` command, the write paths and the append-only advice, and fails acceptance more often. Alternative: append the reference to the definition below a marker, so it is always in context and the supplement prints only the part above. Which do you prefer? Either way, a small run per model before the rerun (work package 5) should compare acceptance rates with the current prompts.

8. **The exp1 sentence "Punishment costs twice ... so it pays only through the contributions it brings later."** It follows from the rules but may nudge agents toward punishing less. Keep or drop?

9. **What an "idea" is.** The current exp2 list names "the switch decisions" and "the other manager"; the draft uses one setting-neutral list ("such as ... a dependence on the round, a player's history or the group") so that one mode block serves both settings. Acceptable, or should the setting block add its own examples?

10. **The start message.** Unchanged: "Design your rule." (version 1) and "Design version k of your rule." (`pipeline.py`). Print it in the supplement with the prompts?

11. **The model line of the Claude definitions.** `policy-finder.md` says `model: opus`, `policy-finder-single-idea.md` says `model: claude-opus-5-5`. The open-weight runs do not read it, but a Claude run of the two modes would use different model lines. Make them equal in the build step?

## Decided on 2026-11-29

- **No examples of ideas in the one-change block.** The sentence defining an idea no longer lists what an idea could be (it read: "such as what a contribution is compared with, how a shortfall becomes punishment, a cap, or a dependence on the round, a player's history or the group"), and the seed note's last sentence no longer lists dimensions (`seed_note.md`). Reason: the lists hand the agents the menu of ideas, which the analysis of what agents come up with must not contain; the runs of 28 and 29 November had the longer list of the current definitions.
- **No suggested questions in the setting blocks** (question 5 above, decided the same day): the sentence "Questions worth asking include …" is removed from both settings, for both modes. It was in the handover prompts; it pointed agents at timing, switching and the human managers.
