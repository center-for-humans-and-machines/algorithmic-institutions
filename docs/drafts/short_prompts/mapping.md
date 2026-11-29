# From the four definitions to the blocks

Drafts for Levin to edit. Sources: `.claude/agents/policy-finder.md`, `policy-finder-exp1.md`, `policy-finder-single-idea.md`, `policy-finder-exp1-single-idea.md` on `origin/policy-finder-open-weights` (a21b81e8). Nothing under `.claude/agents/` is changed on this branch.

## Word counts

Body of the definition only (no frontmatter). "Words" counts tokens with a letter or digit, so table pipes and dashes do not count; `wc -w` in brackets.

| Mode, setting | Before (current file) | After (assembled prompt) | Technical reference (not printed) |
|---|---|---|---|
| zero-shot, exp2 | 1,770 (1,856) `policy-finder.md` | 1,004 (1,049) | 509 |
| zero-shot, exp1 | 1,854 (1,942) `policy-finder-exp1.md` | 987 (1,033) | 511 |
| one-change, exp2 | 2,586 (2,693) `policy-finder-single-idea.md` | 1,268 (1,320) | 773 |
| one-change, exp1 | 2,651 (2,760) `policy-finder-exp1-single-idea.md` | 1,251 (1,304) | 775 |

Blocks (after Levin's decisions of 2026-11-29): core 729, setting exp2 270, setting exp1 253, zero-shot 7, one-change 271. The supplement prints each block once: about 1,530 words for all four prompts. The one-change prompts are about 60 words over the 1,200 target. The core grew by the tool budget, the note caps and the free exploration it now grants both modes; the one-change block shrank by the paper-or-analysis rule.

The zero-shot and one-change prompts of a setting are identical except for the mode block, which is the last section ("Your task"). The setting block differs between exp2 and exp1 in the game, the score, the input table and the evidence.

## How the four definition files would be generated

- Blocks live in one folder, e.g. `scripts/policy_finder/prompts/` (`core.md`, `setting_exp2.md`, `setting_exp1.md`, `mode_zero_shot.md`, `mode_one_change.md`, `reference.md`), plus a small frontmatter table per output file (name, description, model, tools, disallowedTools, omitClaudeMd, exactly as now).
- A script, `scripts/policy_finder/build_prompts.py`, writes the four files under the names the pipeline expects (`export_instance.py`: `SETTINGS[...]["agent"]` and `MODE_AGENTS`): `policy-finder.md` (zero-shot, exp2), `policy-finder-exp1.md` (zero-shot, exp1), `policy-finder-single-idea.md` (one-change, exp2), `policy-finder-exp1-single-idea.md` (one-change, exp1). Body = `core.md` with `{{setting}}` and `{{mode}}` replaced, the leading HTML comment of each block stripped. The generated files stay committed (the export copies them from the worktree), and a test fails when they differ from a fresh build.
- The same script writes four reference files, `reference.md` filtered by its `<!-- only: X -->` sections, e.g. `scripts/policy_finder/prompts/reference_<mode>_<setting>.md`. `export_instance.build` copies the one that matches the instance's mode and setting to `{{instance_dir}}/policy_finder_reference.md` in the export. While the folder is `.claude/`, `CLAUDE_KEEP` gains that path (today `_prune` deletes everything in `.claude/` but the definitions and `policy_finder.json`). The build replaces `{{instance_dir}}` with the folder's name (see below).
- Two code points depend on the text and need a change with the switch: `export_instance.OPENCODE_WORDING` raises unless the definition says "the Edit tool", which now sits in the reference only (apply the wording to the reference file instead, or drop the check); and the docstrings of `change_note.py`, `scramble_data.py` and `rule.py` cite the definitions by section.
- Alternative to a separate file: append the reference to each definition below a marker line, so it is in the agent's context and the supplement prints only what is above the marker. That costs about 500 to 830 words of context per agent but removes the risk that an agent never opens the reference (open question 3).
- The four exp2 variants not covered here (`policy-finder-exp2-diff.md`, `policy-finder-exp2-multi.md`) stay as they are.

## What happened to each section

Z = the two zero-shot (free) definitions, O = the two one-change (single-idea) definitions.

| Section (in) | Content | Now in | Reason |
|---|---|---|---|
| Frontmatter (Z, O) | name, description, model, tools, disallowed tools | build step | not prompt text |
| Opening paragraph (Z, O) | role, one rule config, isolated container | core, first paragraph | kept, merged with the write and network limits |
| The game (Z, O) | players, rounds, endowment, pool, punishment, switching (exp2) or timeouts and payoff formula (exp1), the goal | setting blocks | kept; exp2 gains the timeout rule and the switch rounds as t |
| The game (Z, O) | `docs/reports/basics*.md` has the rules in full | reference, What to read | a path |
| Testing paragraph (Z, O) | tested against artificial humans; `ah` in the other group (exp2) or alone (exp1); judged by pool or average payoff | core, How the rule is scored; setting blocks (opponent, score) | kept, the score now stated exactly (see Facts) |
| Testing paragraph (Z, O) | "you do not run that simulation ... its untested state is expected, not a gap in your work" | core, one clause ("you do not run it") | shortened; see Kept although unsure |
| Your instance (Z, O) | the keys of `.claude/policy_finder.json`, `PYTHONPATH=src <python>` | reference, Your instance | technical; core names the file and what it holds |
| Your instance (Z, O) | write paths, read-only, no network, no git | core (write only rule, notes, own scripts; no network); reference (paths, no git) | the limit stays in the prompt, the paths move |
| What to read (Z, O) | the human data and its mirrored copies | setting blocks (what the data is, keep one copy); reference (paths, dedup keys) | the copy rule changes every number the agent computes, so it stays in the prompt |
| What to read (Z, O) | the reference sims | setting blocks (what they are); reference (paths) | |
| What to read (Z, O) | `src/aimanager/` files to read | reference | paths |
| What to read (exp1) | "`docs/reports/basics.md`, if present, is a different game" | dropped | the exp1 export removes that file (`export_instance.SETTINGS["exp1"]["deny"]`) |
| Earlier versions (Z) | layout of earlier versions, from version 2 on | dropped from zero-shot; reference (one-change part) | zero-shot runs version 1 only (plan: "independent first rules only ... one generation"); see open question 6 |
| Earlier versions (O) | seed rule: never punishes, no parameters, single-point sweep | mode block (one sentence); reference (files) | |
| Earlier versions (Z, O) | `sweep.json`, `per_round*.parquet`, `landscapes.json`, `final/` field by field | reference, Earlier versions | file formats |
| Earlier versions (Z, O) | "your version is compared with the highest of the earlier versions' final results" | mode block (`base_version` is the version with the highest score) | in one-change this is how the base is chosen |
| The rule config (Z, O) | commented YAML example | core (the four entries as a list); reference (a plain example) | the list says the same in fewer words; the example is a format check, not a behaviour |
| The rule config (Z, O) | when the code runs, what it sees, axes, `th`, params as 0-d tensors | core | kept |
| The rule config (Z, O) | inputs table | setting blocks | differs by setting |
| The rule config (Z, O) | `c[..., -1]` is this round | reference | follows from the table |
| The rule config (Z, O) | GPU, `device=c.device` | reference | `validate-rule` rejects a violation with a message naming the fix, so the agent learns it at the check |
| The rule config (Z, O) | `punishment` one per player, clamp 0–30, floored | core (clamp); setting (own group only; exp1: timed-out dropped) | kept |
| The rule config (Z, O) | runs at rounds 0, 11, 23 on every design point | reference | technical; `validate-rule` does it |
| The rule config (Z, O) | no imports, no builtins | core | limits what the code may do |
| The rule config (Z, O) | "the example only shows the format; every declared parameter must be read" | core (code must use every parameter); reference (format only) | |
| The rule config (O) | `params: {}` and `sweep_config: {}` for a rule without parameters | reference (all modes) | technical |
| The rule config (Z, O) | sweep of `sobol_points` points, int ranges equally often, re-check on fresh seeds | core, How the rule is scored; core, `sweep_config` entry | kept, the count is not printed (it is in the instance file) |
| The rule config (Z, O) | ranges matter; where best values lie; wider vs narrow; edge means stopped short; thinner sampling | core, How the rule is scored | kept, shorter |
| The rule config (Z, O) | "every point must satisfy the constraints" | core, `constraints` entry; reference | kept: `validate_rule` fails on any design point that violates one |
| How to work 1 (Z) | study human data and sims; exp2: switching, leaving; exp1: end of game, timeouts, cost of punishment | core step 1 (free study, now for both modes) | the suggested questions dropped (decided 2026-11-29) |
| How to work 1 (O) | read the base's rule, notes and results, later versions' notes | mode block (read the chain's earlier notes); core step 1 (free study) | |
| How to work 2 (Z, O) | hypothesis; drafting and revising along the way is fine, say what changed | core step 2; "changes of mind belong in them" | permission to draft early dropped as implied |
| How to work 2 (O) | choose the change and justification; pre-register the metric; run once | dropped | free exploration in both modes (decided 2026-11-29) |
| How to work 3 (Z, O) | `min_params` to `max_params` parameters, logical generalisable reading | core, `params` entry | kept |
| How to work 3 (O) | copy the base rule and make the one change | mode block ("Everything else stays as in the base") | |
| How to work 4 (Z, O) | leave values to the sweep; say where the best values are expected | core (ranges); Hypothesis template ("where you expect its best value") | |
| How to work 5 (Z, O) | `validate-rule` command, fix until it passes | core step 4; reference (command) | |
| How to work 6 (Z, O) | append the last sections; `grep` the headings; acceptance rejects anything else | core ("these exact headings"); reference (grep, consequence) | |
| Your notes (Z, O) | sketchbook, plain first person, hunches and changes of mind, read by researchers | core | kept, shorter ("it does not need to be polished" dropped) |
| Your notes (Z, O) | append only, `cat >>`, the Edit tool, never rewrite with a script | core (append to the end); reference (how) | tool hints |
| Your notes (Z, O) | template | core | headings unchanged; placeholders shorter |
| Your notes (Z, O) | number in order, add rather than rewrite, a dead end is worth recording | core ("dead ends ... belong"; "written as each step happens") | |
| Your notes (O) | `## Change` template, "keep these labels, one line each", one change and at least one justification | mode block | five fields: Base version, Operation, Idea, Evidence (pointer to exploration or finding numbers), Paper (optional); Justification, Claim, Analysis and Expected dropped |
| Final report (Z, O) | hypothesis or change, parameters and ranges, notes path | reference, When you finish | harness: the report goes to the relay |
| One change (O) | base is the highest final result; a lowering change is not built upon | mode block | kept |
| One change (O) | what an idea is (list); add, remove, modify | mode block | the exp2 list's "the switch decisions ... the other manager" dropped so that one block serves both settings (it is "such as") |
| One change (O) | everything else stays; only the changed idea's parameters; re-centre an edge range and say so | mode block | kept |
| One change (O) | at the parameter limit an added idea has no parameter | mode block | kept |
| One change (O) | paper: from memory, title and author enough, year and venue if known, finding relied on, only work you are confident exists, "need not be exact in every detail" | mode block ("cite a study from memory, and only if you are confident it exists"); template field Paper, optional | the leniency sentence and the title-and-author guidance dropped |
| One change (O) | analysis: one script, one number, pre-register, run once, record whatever it is; fix and rerun only on an error with no number | dropped | free exploration in both modes (decided 2026-11-29) |
| One change (O) | script path and data-root argument | dropped | free exploration in both modes (decided 2026-11-29) |
| One change (O) | "at most one paper and at most one metric, at least one of the two" | dropped | free exploration in both modes (decided 2026-11-29) |
| One change (O) | no other analyses; reading and `validate-rule` are not analysis; everything recorded | dropped | free exploration in both modes (decided 2026-11-29) |
| One change (O) | `test_data/` described | dropped | free exploration in both modes (decided 2026-11-29) |

## Kept although unsure

Sentences I could not rule out as carrying behaviour, kept for that reason:

1. Core: "you do not run it" (from "its untested state is expected, not a gap in your work"). The long form was written to stop agents from trying to simulate or from reporting the missing test as a failure; the short form may not do that as well.
2. (Removed on 2026-11-29: the "Questions worth asking" sentences.)
3. Setting exp1: "Punishment costs twice ... so it pays only through the contributions it brings later." It follows from the rules but is an interpretation that may make agents punish less.
4. Core: "hunches, dead ends and changes of mind belong in them". Shapes the notes that are analysed after the fact.
5. Core: the ranges paragraph (centre, prefer wide, thinner sampling, edge). Changes the sweep ranges and so the score.
6. Mode: "only if you are confident it exists" (about a cited study).

Gone with the decisions of 2026-11-29: "Everything you run is recorded", the fix-and-rerun exception of the one analysis, and the `Expected` field.

## Facts checked against the repository

| Fact in the blocks | Source |
|---|---|
| exp2: 8 players, two groups of 4 at the start; a group can hold 0 to 8 | `configs/simulation/manager_testing/25_LEVIN_run1_ah_zero_pairings_batched.yml` (`n_agents: 8`, `agent_groups: [0, 0, 0, 0, 1, 1, 1, 1]`), the sweep's template (`generate_sim_config.TEMPLATE`); `docs/reports/basics.md` ("Eight players form two groups of four ... anything from 0 to 8"); `manager/rule.py` `SETTINGS["exp2"]` (`n_players: 8`, `n_groups: 2`) |
| exp1: 4 players, one group | `configs/simulation/manager_testing/29_EXP1_reference.yml` (`n_agents: 4`); `rule.py` `SETTINGS["exp1"]` |
| 24 rounds, t = 0 to 23 | template `n_rounds: 24`, `n_episode_steps: 24`; `rule.py` `RULE_INPUTS` ("t, the round, 0-23"); `basics.md` |
| endowment 20, contribution 0–20 | `basics.md`; template `n_contributions: 21` |
| pool = 1.6 × contributions − punishments, shared among valid members | `manager/environment.py` (common good: `sum_contribution * 1.6 - sum_punishment`, divided by the valid count, 0 without one); `simulation/pool_scores.py` (`1.6 * c - p`) |
| punishment 0–30, clamped and floored | `manager/api_manager.py` `RuleBasedManager._punish`: `clamp(0, n_punishments - 1).to(th.int64)` with `n_punishments=31` (cast after clamp to ≥ 0 is a floor); `rule.py` docstring |
| only the rule's own group is punished (exp2) | `api_manager.py` `_punish`: `th.where(now == group, raw, out)`, the rule run once per group |
| a timed-out player contributes 0, is not punished, gets no share | `environment.py` (contribution and punishment zeroed where not valid; pool divided by the valid count); template `timeout_contribution: 0`; `basics.md` (Timeouts) |
| exp1: a timed-out player's `c` reads 0 | `rule.py` `SETTINGS["exp1"]["zero_timeouts"] = True`, `rule_inputs` |
| switches after the 4th, 8th, 12th, 16th, 20th rounds (t = 3, 7, 11, 15, 19) | `environment.py` (switch when `(round + 1) % switch_every == 0` and `round + 1 < n_rounds`); template `switch_every: 4`; `basics.md` ("After rounds 3, 7, 11, 15 and 19 (the 4th, 8th, ... 20th round)") |
| inputs exp2: `c`, `valid`, `p`, `in_group`, `t`; exp1: `c`, `valid`, `p`, `t`; shapes [games, players, t+1] and `p` [.., t] | `rule.py` `RULE_INPUTS`, `SETTINGS`, `rule_inputs` |
| `p` includes punishments by either manager | `rule.py` `RULE_INPUTS` comment; `rule_inputs` passes the full punishment history |
| code runs after the round's contributions, before its punishments | `rule.py` comment above `RULE_INPUTS` |
| no imports, no builtins, `th` only, params as 0-d tensors | `rule.py` `_names` (imports), `run_rule` (`"__builtins__": {}`, params as `th.tensor`) |
| every declared parameter must be read; names reserved | `rule.py` `read_rule` |
| `sweep_config` forms; int range takes each integer equally often | `rule.py` `_check_sweep_config`, `sobol_design` |
| constraints: comparisons over params, every design point must satisfy them | `rule.py` `read_rule`, `validate_rule` (`check_params` on every point) |
| dry run at rounds 0, 11, 23, no NaN | `rule.py` `DRY_RUN_ROUNDS`, `run_rule` (NaN check) |
| device rule | `rule.py` `_check_devices` |
| exp2 score: own group's pool per round, 0 when empty, mean over rounds and games, in games against `ah` | `simulation/pool_scores.py` (definition 4: `group_round_scores` sum, `.groupby("episode").mean()`, empty group 0); `generate_sim_config.ANCHOR = "ah"` |
| exp1 score: mean payoff of valid players per round (0 if none), summed over rounds, averaged over games | `pool_scores.group_payoff_scores` |
| re-check on fresh seeds; a version's result is the final run | `generate_sim_config.py` (`FINAL_EPISODES = 2000`, `FINAL_SEED`, `FINAL_TOP = 5`); `instance_settings.py` docstring (`base_version`: the GP peak's pool in the final `sweep.json`) |
| `base_version` = the earlier version with the highest final result | `instance_settings.py` docstring |
| seed rule never punishes, no parameters | `scripts/policy_finder/seeds/single_idea.yml` |
| exp2 human data: 50 games, each stored twice mirrored | `basics.md` |
| exp1 human data: groups of 4, 8 or 16 rounds, human manager or rule with random parameters | `basics_exp1.md` |
| reference sims: exp2 `ah` vs `zero`; exp1 `zero` and `humanlike` | `basics.md`; `basics_exp1.md`; `export_instance.AGENT_DATA`, `SETTINGS["exp1"]["agent_data"]` |
| parameter limits: zero-shot 1 to 5, one-change 0 to 4 | `campaigns/dais-dsv41-exp2.yml` and the other free campaigns (`min_params: 1`, `max_params: 5`); `campaigns/dais-single-exp2.yml` (`iterate_max_params: 4`) with `campaign.py` (`--min-params 0 --max-params <iterate_max_params>`) |
| the five-field `## Change` template and the current check | `change_note.py`: a note without a Paper (and with no Analysis field) fails today's "no justification" rule, so the check must change with the template (see Changes of 2026-11-29) |
| the reference's example rule is valid | `validate-rule` on it, `--setting exp2` and `--setting exp1`: valid |

On "two groups of 8": the code and the docs agree that the two-group setting has eight players in all, two groups of four at the start (`agent_groups: [0, 0, 0, 0, 1, 1, 1, 1]`), and that switching lets a group hold anywhere from 0 to 8. The tensors the rule sees have 8 players because they cover both groups. The docstring of `rule.py` ("two groups of 8 players in all") is correct but easy to misread; the current definitions say "8 players in two groups", also correct.

A second wording difference, not an error: the current definitions say switches happen "after rounds 4, 8, 12, 16 and 20" (counting from 1), `basics.md` says "after rounds 3, 7, 11, 15 and 19" (`round_number`, from 0). The draft gives both (the 4th ... 20th round, t = 3 ... 19), since the code sees t.

## Changes of 2026-11-29 (Levin's decisions)

### Free exploration in both modes

The core's step 1 now grants both modes free study of the data, the simulations, the game's description and the code; the zero-shot block is one sentence ("Write a rule from scratch."), and the one-change block says the agent may explore as freely before making its change. The modes now differ only in the task: a rule from scratch, or one change to `base_version` after reading the chain's earlier notes.

The `## Change` template keeps five fields: `- Base version:`, `- Operation:`, `- Idea:`, `- Evidence:` (what the change rests on, with the numbers of the explorations or key findings) and `- Paper:` (optional, only if one was drawn on). Dropped: `- Justification:`, `- Claim:`, `- Analysis:`, `- Expected:`.

What `scripts/policy_finder/change_note.py` would have to change:

- `LABELS`: add `evidence`; `analysis`, `claim`, `justification` and `expected` are no longer template fields (keep them parseable for old notes).
- `check`: the rule "no justification: neither '- Paper:' nor '- Analysis:' is given" goes; under acceptance by template only, the check is that the labels Base version, Operation, Idea and Evidence are present with a value (Paper is optional and never required).
- `check`: the content checks (base_ok naming the instance's base, `operations` rejecting two operations, `NO_IDEA`) are content, not template; by the plan's "hard facts only" they move to the after-the-fact analysis. If you keep them, they work unchanged on the new template.
- `HEADINGS` and `check_notes` stay as they are.
- With the one-analysis rule gone, the export's `test_data/` (`scramble_data.py`, called from `export_instance.build` for single-idea instances) has no purpose in this mode and can go; the reference's "The analysis script" part is removed.

### Notes as what the next version learns from

One sentence in the core: "Record also what you checked that did not hold, since the next version reads these notes." Both modes keep `## Explorations` and `## Key findings` as required sections.

### Length caps on what is passed on

Stated in the core: the next version receives Explorations cut at 6,000 characters, Key findings at 2,500 and Hypothesis (with its `### Justification`) at 3,000, each marked where it was cut; the full note is kept, and length never leads to rejection. The one-change block adds that the `## Change` section is passed on whole. Measured on 28 and 29 November: median note 15,700 characters; Explorations about 8,000, Key findings 2,000, Hypothesis 3,900, Change 1,300. So a typical Explorations section and Hypothesis are cut, Key findings mostly not.

Where it would be implemented (not implemented here): in `export_instance.build`, after the worktree is copied and pruned and before the leak check and the manifest, rewrite each earlier version's notes in the export, `notes/policy_finder/<name>[-v<j>].md` other than the current `rule_name`. A section runs from its heading to the next heading of the same or a higher level (`## Hypothesis` includes `### Justification` and ends at `## Change`). The cut is at the last line break before the cap, so no line is split. The worktree keeps the full notes; `collect` never copies an earlier version's notes back, and the manifest is taken after the cut, so the shortened files are not strays. The observation app is unaffected: it reads the worktree's full notes.

The marker, on its own line where the text stops:

```
[cut: the next 2,214 of 8,214 characters of this section are not shown; the full note is kept]
```

### Tool budget

Stated in the core: 100 tool calls per session for both modes and every model; every call counts, including writing the rule and the notes; a reminder when 10 are left; at the limit the session ends and is judged only by whether the rule works and the notes use the template. Measured: one-change median 50 calls (90th percentile 69), zero-shot median 71 (90th percentile 95). Neither harness enforces a call count today (`agent_runner.py` and `opencode_run.py` set time limits only), so this needs implementing before the run: counting tool parts and injecting the reminder in `opencode_run.py`, and an equivalent for the Claude harness, with the limit-ended session then going to the usual acceptance check (plan: "an attempt that ended at a limit is accepted if it left a valid note and rule").

### The instance folder

The blocks and the reference write `{{instance_dir}}` wherever the instance folder is named (`{{instance_dir}}/policy_finder.json`, `{{instance_dir}}/policy_finder_reference.md`). Levin wants `.claude/` renamed on the open-weight path; the name is to be decided (candidate `.policy_finder/`). The handover (Claude) path keeps `.claude/`. The build step fills the placeholder per harness; the export (`CLAUDE_KEEP`, `_prune`), `instance_settings.py`, `check_instance.sh` and `pipeline.py` read `.claude/policy_finder.json` today and would need the same switch.

### One-group sentence still open

"Punishment costs twice ... so it pays only through the contributions it brings later." stays in `setting_exp1.md`, undecided (open question list).
