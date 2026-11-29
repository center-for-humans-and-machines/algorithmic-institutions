# Instructions given to the AI coder (2026-11-29)

The coding was done by an AI agent (Claude Opus) that received the two instructions below from the session that coordinated the work (Claude Fable). They are reproduced as sent, with local file paths shortened. They were not stored in the repository at the time.

## Instruction 1: clustering of the changes

Task: a simple clustering of the ideas that LLM agents implemented in an automated rule-search, for an illustrative manuscript figure (a stacked bar per generation: which kind of idea the change implements). Keep it simple and transparent; this is a first pass, not a methods paper.

Background. In "single-idea" campaigns each chain starts from the rule that never punishes (version 1) and every later version is written by an agent that makes exactly one change to a punishment rule for a public goods game, and writes a note about it. The setting "exp2" is two groups of 8 with members switching groups at fixed rounds; "exp1" is one group of 4. The agent definitions that fix the note's layout are `.claude/agents/policy-finder-single-idea.md` and `.claude/agents/policy-finder-exp1-single-idea.md` (read them first: the note has a change section with labelled lines such as the idea, the evidence and `- Paper: …`).

Data: the change notes and rule files of the DeepSeek campaigns (20 chains, up to 20 changes) and the GLM-5.3 campaigns (10 chains, 10 changes), and the re-evaluated score of every version.

Priority: DeepSeek exp2 is the main figure. Then DeepSeek exp1 and GLM exp2/exp1 with the same category scheme, so models can be compared.

Method (state it in the report in a few plain sentences):
1. Extract per version: chain, version number (generation), the stated idea in one line, the paper line, and a short description of what changed in the rule.
2. Build the category scheme from the data: read a spread of notes (early, middle, late; several chains), propose about 6 to 9 mutually exclusive categories at the level a reader of a general-science paper would understand (my reading of a few chains suggests things like: whom to punish and relative to what reference; how strongly / the shape of the charge; timing within the game such as front-loading or an end cutoff; reactions to group switching; targeting/efficiency fixes; simplification or removal; parameter re-ranging). Use what the data shows, not my list. Write one definition and two real examples per category. Fix the scheme before coding everything.
3. Code every version into exactly one primary category (and optionally one secondary), by reading its note. You do the coding yourself by reading; do not call any external model API. Record a one-line justification per version so a human can check it.
4. Check: re-code a random sample of 40 notes blind to your first labels (in a fresh pass, ideally a subagent of yours given only the scheme and the notes) and report the agreement; list the disagreements.
5. Also record per version whether the change became the chain's new best (re-evaluated score above every earlier version of that chain), so the figure can later show which kinds of ideas pay off.

Deliverables: a report with the method, the category scheme with definitions and examples, the agreement check, the main findings in plain language (which kinds of ideas come early and which late; which kinds most often produce a new best; how DeepSeek and GLM differ), and what is not done; the coded table (model, setting, chain, generation, primary, secondary, idea one-liner, paper, re-evaluated score, new best, justification); a plotting script for the stacked bars per generation.

## Instruction 2: features contained in each rule

Follow-up for the manuscript figure. A second version of the idea panel should show, per generation, the fraction of rules that CONTAIN a feature (a state of the rule), instead of the kind of change made at that generation (an event). So for every coded version: which features its rule contains.

Add one row per version with a 0/1 column for each feature category (REF, SIZE, TIME, HIST, SELECT, SWITCH; SIMPLIFY is not a feature of a rule). Definitions, to keep it consistent with your scheme: a rule "contains" a category if its code has at least one active component of that kind, e.g. TIME: any dependence of the charge on the round (fade, cutoff, front-loading, grace); SWITCH: any dependence on switch rounds, newcomers, group size or the other group; HIST: any dependence on the player's own earlier rounds or earlier punishments; SELECT: only-the-k-worst, rank multipliers, group-state gates; REF: a reference that is more than a fixed constant (peer mean/median/best, ratchets, moving targets), and separately a column REF_FIXED if you can tell cheaply that the reference is a fixed target only; SIZE: a charge that is not plain linear in the shortfall (convex/concave, deadband, caps, budgets). If these definitions do not fit what you saw, adjust them and say how.

How: derive it from the rule itself, not only from the change labels. The practical route is ancestry plus corrections: follow each version's base back to the seed, accumulate the categories of add/modify changes, and handle removals (SIMPLIFY and any change whose justification says a component was removed or replaced) by reading the rule code of that version. Then validate against the code directly: for a random sample of 40 versions (stratified over early, middle and late generations) read the rule's code block and check all columns; report the error rate per column and fix systematic errors. If a cheap direct detection from the code is reliable for some columns (e.g. TIME: the code uses `t`; HIST: it indexes earlier rounds or `p`), use it and say so.

Also give, per chain and generation, which version is the chain's best so far by RECORDED score (the selection the search itself used), so the features of each chain's current best rule can be plotted as well as those of each generation's new rule.

Add a short section to the report (method, validation numbers, two or three findings: which features nearly every final rule contains, which are tried and dropped), and extend the script with one figure: fraction of chains whose current best rule contains each feature, against the number of changes, one line per feature.

## What the coder itself decided

The eight categories, their order of precedence and the tie-break notes were proposed by the coder from the data, as instruction 1 asked, and fixed before the full coding. The coordinating session suggested candidate themes (listed in instruction 1, step 2) and candidate feature definitions (instruction 2). No human saw or approved the scheme before the coding.
