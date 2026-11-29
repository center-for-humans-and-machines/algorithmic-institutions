# [DRAFT] Slim the open-weight policy finder to its essentials

## Goal

Make the difference between the handover version (commit `324293f1`, 2026-11-26) and what we run as small as possible, so that little needs human review and the handover path stays exactly as Yannik left it. Everything is rerun once the setup is stable; the state that produced the results of 28 and 29 November is tagged `open-weights-2026-11-29`.

## Decisions (Levin, 2026-11-29)

- **What the paper compares:** the one-change mode against zero-shot rules. No free mode with generations and pruning on the open-weight path.
- **Models reported:** DeepSeek-V4.1-Flash, Hy4, GLM-5.3, Kimi K3.1 Pro. Qwen3-Coder-Next is kept for debugging and not reported.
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
2. **Rule:** it loads, passes `validate-rule`, and its simulations run.

Removed from the decision: counting operation words, base names and idea lines; the requirement that the paper or analysis field is non-empty; discarding an attempt because a step reached the output limit, the context overflowed, or the loop guard fired. Limits remain as protection against stalls: they end a session; the result is then judged by the two facts above.

One attempt count for every harness. Two failure classes: the model server or the cluster was down (retried, not counted), and everything else.

### Prompts short enough for the supplement

The four agent definitions (1,900 to 2,850 words each) are rebuilt from blocks: a shared core, a setting block (two-group or one-group), a mode block (zero-shot or one-change), and a technical reference that is not part of the printed prompt. Zero-shot and one-change then differ by one block, which is the paper's comparison. Target: about 900 to 1,200 words per assembled prompt. A draft is being written for Levin to edit; agent instructions change only with his approval. Because prompt length can carry behaviour, the short prompts get a small run per model before the rerun.

### Removed or parked

| Piece | Why it existed | What happens |
|---|---|---|
| The "comparable" four-lineage subset, the 70% bar, the cross-fit | The comparison with Opus's free runs | Removed from the re-evaluation's output |
| Free mode with generations and pruning on the open-weight path | The comparison with Opus | Not run; the campaign files go |
| The tail rule and lineage scheduling as a setting | Compute saving | Removed; chains are independent by construction in the one-change mode |
| Rounded and sorted copies of earlier results in the agent's export | Qwen's small context | Removed; agents read the files as the pipeline wrote them, as at the handover |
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
- **No `.claude/` folder in the open-weight version:** the agent's instance folder gets a neutral name there (candidate `.policy_finder/`); the handover path keeps `.claude/`.

## Open points

- **Zero-shot size.** How many independent first rules per model and setting: the number of chains (10 or 20), or as many as the one-change mode scores in total. The second makes the comparison budget-matched; the first is the "first attempt" a reader expects. To be decided before the rerun.
- **Kimi.** Its server crashed under long-context load on the development build. A resume with prefix caching off is running (job 1000906). If it does not hold, Kimi waits for a released vLLM that supports it.
- **Hy4's limits.** The raised output limit (65,536) has not run on a real server.
- **Run sizes for the rerun.** One size for all four models (chains × changes), given Hy4's and GLM's speed.

## Work packages (after sign-off)

1. Acceptance: reduce the note check to the template; accept limit-ended attempts with a valid result; one attempt count; two failure classes. Tests.
2. Remove the tail rule, lineage scheduling, the comparable subset, the bar and the cross-fit; remove the slimmed result copies.
3. Make the handover path byte-identical by default; add the comparing test.
4. Prune stage and campaign files; one zero-shot and one one-change campaign file per setting, sized by submission.
5. Short prompts: Levin edits and approves the drafted blocks; the four definition files are generated from them; a small run per model checks them.
6. Update PR #262's description and the review page (it shrinks to the remaining delta).
7. Fable review of the whole change; then a smoke run per model; then the rerun.

Engineering by Opus agents, reviews by Fable agents, as before.
