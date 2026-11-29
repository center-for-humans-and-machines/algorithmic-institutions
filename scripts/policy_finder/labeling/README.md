# Labelling the policy-finder versions

Every agent version of a campaign is labelled after the fact by three open-weight models (DeepSeek-V4.1-Flash, Hy4, GLM-5.3), each rating on its own, with one codebook (`rulebook.md`, one dimension: the features, choose all that apply). The paper reports the majority set and the agreement; a stratified sample is checked by hand.

Raters see code only, never the notes. A version gives one or two items:

- **its rule**, always: its parameters (type, range, definition) and its code;
- **its change**, when a rater is needed for it: a diff of the base version's parameters and code against this version's, lines removed marked `-`, lines added `+`, two lines of context, `...` between distant parts.

What is decided by script, with no rater (`change_kind`): a version with no base version is a **first rule** (no change item); a change whose base never punishes (the seed, or code that only sets zeros) is a **first punishment** (its change features are its rule features); a change whose code equals the base's apart from whitespace and comments is **values only** (only parameters or ranges differ). Every other change is **rated**. Also by script, from the notes: the operation the agent states (add, remove, modify, replace) and the references (the `## References` section; for older notes the Rationale's `Reference:` lines).

The user message is one of two frames (`rate.FRAMES`), followed by the item:

> This is a rule: its parameters and its code. Name the features the rule contains.

> This is a change to a rule: lines removed are marked -, lines added are marked +, unmarked lines are unchanged context. Name the features the change touches.

The chain's name, which carries the model's tag, is replaced by "version <n>" wherever it appears (code comments, parameter definitions).

## The five commands, in order

```bash
# 1. on DAIS (login node): the versions of a run folder, seeds left out
S=/dais/fs/scratch/$USER/policy-finder-labeling
module load python-waterboa/2024.06
python3 scripts/policy_finder/labeling/collect.py <PF_RUNS> --out $S/versions.jsonl

# 2. on DAIS: one job per rating model (infra/dais/labeling.slurm.sh has the
#    submit lines); ratings to $S/ratings/<model tag>.jsonl; resubmit to resume
sbatch -p gpu --qos=g0008 --gres=gpu:8 --exclusive --mem=0 -c 96 --time=04:00:00 \
  --export=MODEL_PROFILE=<profile>,REASONING_EFFORT=high,LABEL_VERSIONS=$S/versions.jsonl \
  infra/dais/labeling.slurm.sh

# 3. on the Mac, after copying versions.jsonl and ratings/ over: the references
python scripts/policy_finder/labeling/references.py --versions versions.jsonl --out-dir labels/

# 4. the table and the agreement report
python scripts/policy_finder/labeling/aggregate.py --versions versions.jsonl \
  --ratings ratings/*.jsonl --out-dir labels/

# 5. the sample for the human check
python scripts/policy_finder/labeling/sample.py --labels labels/labels.csv \
  --versions versions.jsonl --out labels/sample.json
```

Before the first job, `$S` needs `logs/` and `images/` with the profiles' vLLM images (a link to the campaign scratch folder's `images/` will do); for the default model (Qwen3-Coder-Next, debugging only) also `$S/env.sh` with `VLLM_SIF`.

## The files

| File | What it is |
|---|---|
| `rulebook.md` | What the raters are told, sent word for word as the system message and printed in the supplement. Its `## Label: <name>` section is the dimension, with "Choose all that apply." and its categories as `- **<name>**: <definition>` items; `rate.py` reads the categories from there. Any edit changes its hash, and the items are rated again. |
| `collect.py` | Gathers the versions of a run folder (`<PF_RUNS>/campaign/*.json`, the state files, the notes and rules in the worktrees) into one JSONL: campaign, mode, setting, chain, version, base version, stated operation, the notes' sections and references, the rule's and the base's code and parameters, `change_kind`, the recorded score. The seed of a chain (no agent) is skipped. |
| `rate.py` | Rates every item with one model behind an OpenAI-compatible endpoint: the rulebook as the system message, the item in its frame as the user message, temperature 0, guided JSON when the server takes it. Every label is checked against the rulebook, "none of these" only on its own; an invalid answer is asked again, up to 3 times. Records the model, the rulebook hash, the raw answers and token counts; resumable; the key is never printed. |
| `references.py` | Resolves the works the notes cite: each is looked up in OpenAlex, then Crossref (only the citation string is sent, a generic User-Agent, one request a second), cached, and variants of one work are merged. Runs on the Mac. |
| `aggregate.py` | `labels.csv` (a row per version: `change_kind`, operation, each model's rule and change features and the majority sets, the consistency check) and `agreement.md`/`agreement.json` (per feature, for rule and change items apart: pairwise agreement, Cohen's kappa, confusion, Fleiss' kappa; the consistency rate: for rated changes, whether the features in which the base's and the version's majority rule features differ are among the majority change features). |
| `sample.py` | A stratified random sample of items (by item kind, model of origin, mode, majority features; fixed seed) as JSON for the human check page, with the message each rater received. |
