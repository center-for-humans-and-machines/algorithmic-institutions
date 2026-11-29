# Open questions for Levin

## Still open

1. **The zero-shot prompt speaks of later versions.** Zero-shot rules are first versions only, so nobody reads their notes after them. Yet the shared core says "Record also what you checked that did not hold, since the next version reads these notes" and "Later versions receive your notes with each section cut to a cap". Both sentences are true only in the one-change mode. The draft keeps them in the core, so that the two modes differ by the task alone, and the agent is told something untrue that changes nothing it can do. The alternative is to move both sentences into the one-change block: about 60 words more in that block, and the modes then differ in what they are told about their notes. Which do you prefer?

## Needed before a run (follow from the decisions, no choice left)

- `instance_settings.py` writes `setting` only when it is not `exp2`, but the prompt's validation command reads `<setting>` from the instance file. Write it for every instance.
- The campaigns must give 0 to 5 parameters in both modes. Today the free campaigns write `min_params: 1`, `max_params: 5`, and the single-idea ones `iterate_max_params: 4`.
- The seed note (`scripts/policy_finder/seeds/single_idea*.md`) has to take the new headings (`seed_note.md`), or the seed fails the new heading check.
- The tool budget, the note cuts, the renamed headings in `check_instance.sh` and `change_note.py`, and the `policy_finder/` folder are not implemented (`mapping.md` says where).
- `export_instance.OPENCODE_WORDING` needs "the Edit tool" in the definition. That text is now in the reference only.

## Decided on 2026-11-29

- **No examples of ideas.** The one-change block defines an idea without listing what an idea could be, and the seed note lists no dimensions. Reason: the lists would hand the agents the menu that the analysis of their ideas must not contain.
- **No suggested questions in the setting blocks.** "Questions worth asking include …" is removed from both settings.
- **Free exploration in both modes.** A one-change agent may explore the data as freely as a zero-shot agent. The one-analysis rule, the paper-or-analysis justification and `test_data/` are gone, and the modes differ only in the task.
- **Notes are how the next version learns.** One sentence in the core asks the agent to record also what it checked that did not hold.
- **Note sections, for both modes and both paths.** The sections are `## Explorations`, `## Findings`, `## Change` (one-change only: base version, operation, what changed in words), `## Rule` (zero-shot: what the rule does; one-change: the rule after the change) and `## Rationale` (why the rule should work or the change should help, pointing to findings by number, with a paper named only if drawn on and certain to exist). The two modes' notes differ by Change alone.
- **Caps on what is passed on.** Explorations 6,000 characters, Findings 2,500, Change 1,500, Rule 2,000, Rationale 2,000, each cut marked. Rule is passed on only from the version the agent builds on, the other sections from every earlier version. Full notes are kept, and length never rejects a version.
- **Tool budget.** 100 calls per session for both modes and every model, failed and malformed calls included. The reminder "10 tool calls left. Finish the rule and your notes now." comes on the result of the call that leaves ten, and the refused call at the limit gets "No tool calls left. The session ends here." The session is then judged by the rule and the template only.
- **Parameter limit.** 0 to 5 parameters in both modes, printed in the core.
- **Zero-shot is a first version only.** Its prompt has no earlier-versions section.
- **The technical reference is a separate file** in the agent's folder. As a safeguard, the validation command and the write paths stay in the core, one line each.
- **The instance folder is visible and named `policy_finder/`** on the open-weight path. The handover path keeps `.claude/`.
- **The start message is printed in the supplement** (`start_message.md`). The texts stay "Design your rule." and "Design version k of your rule."
- **No `model:` line in the generated definitions.** A Claude run uses the model its session is started with. This is a change to the handover files.
- **The one-group block states the cost of punishment as a fact only:** "Punishment costs twice: it is deducted from the punished player's payoff and from the pool."
- **Kimi K3.1 Pro is parked.** This needs no change to the prompts.

- **The sentences about later versions reading the notes, and the caps, are in the one-change block only** (Levin, 2026-11-29): a zero-shot agent has no later version, so its prompt no longer says so. The core keeps "Record also what you checked that did not hold."
- **Three attempts per version** on the open-weight path. **Zero-shot:** as many independent first rules as there are chains. **The new prompts exist only on the open-weight path;** the handover definitions under `.claude/agents/` are left exactly as they are (Opus is not rerun), so no generated Claude definitions, no heading change and no model-line change there.

## Levin's comments in the manuscript draft (2026-11-29, afternoon)

- **The supplement presents the full prompt, the one-change version,** and marks the passages that the zero-shot version leaves out. So the Change section of the notes and the sentences on what later versions receive sit in the shared core, tagged `only: one_change`; they are not described in the task block. (This replaces the earlier line that they are "in the one-change block only": the zero-shot prompt still does not contain them.)
- **A fourth operation:** replace an existing idea with a different one.
- **The tool budget is stated briefly:** "You have 100 tool calls in this session. A reminder appears when 10 are left; at the limit the session ends."
