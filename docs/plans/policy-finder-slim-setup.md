# [ACTIVE] Slim the open-weight policy finder to its essentials

## Goal

Make the difference between the handover version (commit `324293f1`, 2026-11-26) and what we run as small as possible, so that little needs human review and the handover path stays exactly as Yannik left it. Everything is rerun once the setup is stable; the state that produced the results of 28 and 29 November is tagged `open-weights-2026-11-29`.

## Decisions (Levin, 2026-11-29)

- **What the paper compares:** the one-change mode against zero-shot rules. No free mode with generations and pruning on the open-weight path.
- **Models reported:** DeepSeek-V4.1-Flash, Hy4, GLM-5.3. Qwen3-Coder-Next is kept for debugging and not reported. Kimi K3.1 Pro is parked (see below).
- **Acceptance by hard facts only:** the note uses the template, and the rule works. Whether a change is one change, whether a cited paper exists and whether stated evidence holds are looked at after the fact, not at acceptance.
- **An attempt that ended at a limit is accepted** if it left a valid note and rule.
- **No tail rule.** Every chain gets its fixed number of changes.

## Target state

### Kept (the essential delta)

| Piece | What it is |
|---|---|
| One-change mode | The two agent definitions, the never-punishing seed and its note, the note template, building on the chain's best earlier version |
| Zero-shot | The existing free-mode definitions used for independent first rules only: a campaign of N fresh rules and one generation |
| Rules without parameters | Needed for the seed |
| DAIS path | Simulations on CPUs, the OpenCode harness, one profile per model, the job scripts |
| Re-evaluation | Common seeds; one number per campaign: the rule selected by search score, reported at its re-evaluated score with its standard error |

### Acceptance

A version is accepted when both hold:

1. **Template:** the note has the required headings and fields of its mode.
2. **Rule:** it loads and passes `validate-rule`. A rule whose simulations then fail is recorded as a failed version; that is not part of acceptance.

Removed from the decision: counting operation words, base names and idea lines; the requirement that the paper or analysis field is non-empty; discarding an attempt because a step reached the output limit, the context overflowed, or the loop guard fired. Limits remain as protection against stalls: they end a session; the result is then judged by the two facts above.

Three attempts per version with OpenCode; the handover path keeps its two (see the later decisions below). Two failure classes: the model server or the cluster was down (retried, not counted), and everything else.

### Prompts short enough for the supplement

The four agent definitions (1,900 to 2,850 words each) are rebuilt from blocks: a shared core, a setting block (two-group or one-group), a mode block (zero-shot or one-change), and a technical reference that is not part of the printed prompt. Zero-shot and one-change then differ by one block, which is the paper's comparison. Target: about 900 to 1,200 words per assembled prompt. A draft is being written for Levin to edit; agent instructions change only with his approval. Because prompt length can carry behaviour, the short prompts get a small run per model before the rerun.

### Removed or parked

| Piece | Why it existed | What happens |
|---|---|---|
| The "comparable" four-lineage subset, the 70% bar, the cross-fit | The comparison with Opus's free runs | Removed from the re-evaluation's output |
| Free mode with generations and pruning on the open-weight path | The comparison with Opus | Not run; the campaign files go |
| The tail rule and lineage scheduling as a setting | Compute saving | Removed; chains are independent by construction in the one-change mode |
| Rounded and sorted copies of earlier results in the agent's export | Qwen's small context | Kept on the open-weight path only (Levin, 2026-11-29): with a budget of tool calls, reading a long result file in pieces costs calls. Four significant digits, one design point per line, sorted by score. The handover path gives the files as the pipeline wrote them. |
| The loop guard as a failure class | Qwen's loops | Kept as a stall limit only |
| Dated stage files, one-off campaign files, the superseded DeepSeek set | Run history | Deleted; one stage file and one campaign file per mode and setting |

### The handover path stays untouched

About ten changes currently reach a Claude campaign that sets none of the new options (listed in PR #262 and in the change inventory). Each is either moved behind the DAIS path or dropped, so that a Claude campaign on Raven runs the code of `324293f1` unless it opts in. A test compares the commands and files of a default Claude instance before and after.

### No suggested ideas in the one-change instructions

The one-change definitions as run list what an idea could be (what a contribution is compared with, how a shortfall becomes punishment, a cap, a dependence on the round, on the switch decisions, on a player's history, on the group or on the other manager), and the seed note lists dimensions too. The idea categories found by the coding mirror that list almost one to one, so the analysis of 29 November shows how agents searched a suggested space. Decision (Levin, 2026-11-29): the lists are removed; an idea is defined as "one mechanism with one reading" without examples, and the seed note's last sentence no longer names dimensions. Drafts: `docs/drafts/short_prompts/` on branch `policy-finder-short-prompts`. The zero-shot definitions never had the list.

### Free exploration, a bounded report and a tool budget

Decisions (Levin, 2026-11-29):

- **Both modes explore the data freely.** The one-change rule "a paper or at most one analysis, run once" is removed. The modes differ only in the task: write a rule from scratch, or make one change to the base version, reading the chain's earlier notes.
- **The notes are how the next version learns.** Explorations and key findings stay required sections, and agents are asked to record also what they checked that did not hold.
- **What is passed to the next version is capped per section:** explorations 6,000 characters, key findings 2,500, hypothesis 3,000; the change block is not cut. A cut section ends with a marker. The full note is kept for analysis, and length is never a reason to reject a version. (Measured on 29 November: median note 15,700 characters.)
- **A budget of 100 tool calls per session,** the same for both modes and every model, stated in the prompt. The agent is reminded when 10 calls are left. At the limit the session ends and is judged by the two hard facts; a session that has not written a working rule and its notes by then is a failed attempt and is retried like any other. (Measured: one-change sessions used a median of 50 calls, zero-shot sessions 71, 90th percentile 95.) The wall-clock limit stays only as protection against stalls. How the reminder reaches the model inside a running session is being checked.
- **No `.claude/` folder in the open-weight version:** the agent's instance folder is a visible `policy_finder/` there; the handover path keeps `.claude/`.

### The notes and the prompt, as decided question by question (Levin, 2026-11-29)

- **Parameters:** 0 to 5 for both modes.
- **Zero-shot** is a first version only.
- **The technical reference** is a separate file in the agent's folder; the validation command and where the agent may write stay in the prompt, one line each. If the small run shows models skipping the file, this is revisited.
- **The start message** is printed in the supplement with the prompt.
- **The `model:` line** is removed from the generated definition files.
- **Sections of the notes:** Explorations, Findings, Change (one-change mode only), Rule, Rationale. "Hypothesis" becomes Rule and "Justification" becomes Rationale, a section of its own. Change says which version the agent builds on, the operation, and what changed; Rule describes the rule as it stands; Rationale says why the rule, or the change, should help, and carries the evidence and any paper. The two modes differ by one section.
- **Caps on what is passed on:** Explorations 6,000 characters, Findings 2,500, Change 1,500, Rule 2,000, Rationale 2,000. The Rule section is passed on only from the version built on; the other sections from every earlier version of the chain.
- **Tool budget:** every call counts, including failed and malformed ones. Reminder at ten left: "10 tool calls left. Finish the rule and your notes now." At the limit: "No tool calls left. The session ends here." The mechanism is prototyped (branch `opencode-tool-budget`): a harness add-on counts calls and writes the reminder into a tool result. In a first test with a budget of 12, Qwen did not wrap up after the reminder. Decided: no instruction to write a working rule early; the small run per model shows whether sessions end empty at a budget of 100 with the reminder at ten, and the prompt is changed only on that evidence.

### Kimi K3.1 Pro is parked

It serves on two nodes with the build the recipe's two-node preset pins and passed its smoke and load stages, but the engine dies under real load with an index error in the model's state code (jobs 1000214 and 1000906; the second with prefix caching off, so that is not the cause; two one-node tests did not reproduce it). 41 one-change versions are scored. Retry when a released vLLM supports it.

### The ground truth for the prompt

The Prompts tab of the manuscript draft (Google Doc "Manuscript draft v2") is the ground truth for the prompt text (Levin, 2026-11-29). The blocks on branch `policy-finder-short-prompts` follow it: a change to the prompt is made in the tab, or agreed there, and then carried into the blocks; the prompt files the pipeline uses are built from the blocks, and before a run the prompt an agent actually receives is compared word for word with the tab. Later decisions recorded there: the supplement shows the full one-change prompt with the passages marked that zero-shot agents do not receive; a fourth operation, replace; a short sentence for the tool budget.

## Decided on the plan's open points (Levin, 2026-11-29)

- **Zero-shot size:** as many independent first rules as there are chains. The paper is not about showing that accumulation is more efficient per rule.
- **The rerun starts with DeepSeek only:** 20 chains of 20 changes, and 20 zero-shot rules, per setting.
- **Three attempts per version** on the open-weight path. An attempt is one agent session for a version; a session that ends without a working rule and notes is followed by a fresh one, up to three. The paper reports, per model, how many versions needed more than one.
- **The new prompts exist only on the open-weight path.** Opus is not rerun, so the handover definitions under `.claude/agents/` stay exactly as they are: no new headings, no generated files, no model-line change there. The handover path is untouched in code and in prompts.
- **What later versions read is said in the one-change prompt only;** a zero-shot agent has no later version.

## Decided during the build (Levin, 2026-11-29 and 30)

- **One-change mode is open-weight only.** A shared seed broke the Claude one-change path, and Opus is not rerun, so the mode was removed there.
- **Attempts:** three with OpenCode, two on the handover path as before. A run lost to the model server or the cluster is not an attempt.
- **Result files in table form on the open-weight path:** the column names once, one row per design point, best first, four significant digits. Three digits alone left 45 of 187 files over the size an agent reads in one call; the table form leaves none. The handover path gives the files as the pipeline wrote them.
- **The OpenRouter path is removed** from the pull request.
- **The start message is passed on standard input,** because OpenCode wrapped arguments with spaces in quotes.
- **Instance creation takes a lock on node-local storage,** since two campaigns in one job raced on the repository's configuration. Two jobs therefore need separate checkouts and run folders.
- **A References section in the notes** after the Rationale: the published work closest to each idea, at most one per idea, or "none". Required by acceptance; passed on with a cap of 1,000 characters. The other caps stay as decided.
- **Acceptance validates the rule in the simulation image on DAIS** (torch 1.11). The agent's environment (torch 2.5) accepts code the image rejects. Implemented after the DeepSeek rerun started; tested, not yet run in a campaign.
- **The pull request for review is #263** (`policy-finder-dais-review`), cut to the changes the new setup needs, in five parts; #262 and #246 are closed.
- **Labelling:** one rulebook with features (choose all that apply), applied to rules and to changes; raters see code only; ratings by DeepSeek, Hy4 and GLM. Rule ratings are primary. Branch `policy-finder-labeling`; the rulebook is preliminary.

## The DeepSeek rerun (2026-11-29/30)

20 chains of 20 changes and 20 zero-shot rules per setting, reasoning effort high, 100 tool calls, three attempts. Scores re-evaluated on common seeds.

| | One-change, selected rule | Zero-shot, selected rule | Never punishing |
|---|---|---|---|
| Two groups | 72.83 ± 0.29 | 67.98 ± 0.26 | 60.62 ± 0.25 |
| One group | 652.17 ± 0.19 | 649.40 ± 0.21 | 588.21 ± 0.22 |

- **Versions:** 791 of 800 one-change versions scored; 9 failed the check in the simulation image, as did 2 of 40 zero-shot rules. 12 versions needed more than one attempt.
- **Sessions:** 813, median 65 tool calls, none reached 100; 6 ended at the 80-minute limit.
- **Against the run of 28 November (longer prompt, examples of ideas):** the best two-group rule is level (72.83 against 73.01), but the median chain ends about 3 points lower (68.1 against 71.2). In the one-group setting the median chain ends about 1.3 points higher. Which change of the setup causes the two-group gap is not yet tested.
- **References:** the notes list a median of four works per change, mostly carried forward, not one per idea.
- **Rulebook pilot** (DeepSeek as rater, 1,542 items, all valid): the eight features are too coarse; in the one-group setting nearly every rule has a graded amount and a round dependence. Proposed: keep the eight as families and add sub-features. Parked (Levin, 2026-11-30).

## Still open

- **Hy4 and GLM runs** are not started (parked, Levin, 2026-11-30). Hy4's raised output limit (65,536) has not run on a real server.
- **The rulebook** is to be revised and approved before any labels are used.
- **The two-group gap** to the run of 28 November is unexplained.
- **After the labelling:** the idea analysis and the manuscript's panel b are redone.

## Work packages (after sign-off)

1. Acceptance: reduce the note check to the template; accept limit-ended attempts with a valid result; one attempt count; two failure classes. Tests.
2. Remove the tail rule, lineage scheduling, the comparable subset, the bar and the cross-fit; remove the slimmed result copies.
3. Make the handover path byte-identical by default; add the comparing test.
4. Prune stage and campaign files; one zero-shot and one one-change campaign file per setting, sized by submission.
5. Short prompts: Levin approves the drafted blocks; the open-weight path gets its own prompt files assembled from them; the tool budget, the note caps, the new section names in the check, the `policy_finder/` folder and the 0-to-5 parameter limit are built; a small run checks them.
6. Update PR #262's description and the review page (it shrinks to the remaining delta).
7. Fable review of the whole change; then a smoke run per model; then the rerun.

Engineering by Opus agents, reviews by Fable agents, as before.
