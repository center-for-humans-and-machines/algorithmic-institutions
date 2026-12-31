# Labelling the policy-finder versions

Every agent version of a campaign is labelled after the fact by three open-weight models (DeepSeek-V4.1-Flash, GLM-5.3, Mistral-5-Flash), each rating on its own, with one codebook (`rulebook.md`, one dimension: the features, choose all that apply). The paper reports the majority set and the agreement; a stratified sample is checked by hand.

The rulebook is final (Levin, 2026-12-31): it was applied to the extended GLM-5.3 run as
drafted. Do not edit `rulebook.md`, not even its opening "preliminary" line: the raters
receive the file word for word and every rating carries its hash, so a changed file makes
`aggregate.py` leave out all existing ratings.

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
# 1. on DAIS (login node), in a checkout of this branch: the versions of the
#    run folders (their version folders, chains/<chain>/versions/<stem>/),
#    seeds and unscored versions left out; a rerun adds versions that came later
S=/dais/fs/scratch/$USER/policy-finder-labeling/<labelling run>
R=/dais/fs/scratch/$USER/policy-finder-agents/run_folders
module load python-waterboa/2024.06
python3 scripts/policy_finder/labeling/collect.py $R/<run folder> [$R/<run folder> ...] \
  --out $S/versions.jsonl

# 2. on DAIS: one job per rater (the submit lines are in the header of
#    infra/dais/labeling.slurm.sh); ratings to $S/ratings/<model tag>.jsonl
#    (dsv41, glm53, mistral5); resubmit the same line to resume: only items
#    without a valid rating under this rulebook are asked
N="-p gpu --qos=g0008 --gres=gpu:8 --exclusive --mem=0 -c 96 --time=06:00:00 -x daisg205,daisg207,daisg210"
E=PF_SCRATCH=$S,LABEL_VERSIONS=$S/versions.jsonl,REASONING_EFFORT=high,VLLM_CACHE_SHARED=/dais/fs/scratch/$USER/vllm-cache
sbatch $N -J pf_label_dsv41 -o $S/logs/%x.%j.out \
  --export=$E,MODEL_PROFILE=deepseek-v4.1-flash-1017 infra/dais/labeling.slurm.sh
sbatch $N -J pf_label_glm53 -o $S/logs/%x.%j.out \
  --export=$E,MODEL_PROFILE=glm-5.3,LABEL_WORKERS=20 infra/dais/labeling.slurm.sh
sbatch $N -J pf_label_mistral5 -o $S/logs/%x.%j.out \
  --export=$E,MODEL_PROFILE=mistral-5-flash infra/dais/labeling.slurm.sh

# 3. locally, after copying versions.jsonl and ratings/ over: the references
#    and the citation table
python scripts/policy_finder/labeling/references.py --versions versions.jsonl --out-dir labels/

# 4. the label table and the agreement report
python scripts/policy_finder/labeling/aggregate.py --versions versions.jsonl \
  --ratings ratings/*.jsonl --out-dir labels/

# 5. the sample for the human check
python scripts/policy_finder/labeling/sample.py --labels labels/labels.tsv \
  --versions versions.jsonl --out labels/sample.json
```

Before the first job, `$S` needs `logs/` and `images/` with the profiles' vLLM images (a link to the campaign scratch folder's `images/` will do).

## The files

| File | What it is |
|---|---|
| `rulebook.md` | What the raters are told, sent word for word as the system message and printed in the supplement. Its `## Label: <name>` section is the dimension, with "Choose all that apply." and its categories as `- **<name>**: <definition>` items; `rate.py` reads the categories from there. Any edit changes its hash, and the items are rated again. |
| `collect.py` | Gathers the versions of one or more run folders (`<PF_RUNS>/campaign/*.json`; each version's state, notes and rule from its version folder, else the worktrees) into one JSONL: run folder, campaign, mode, setting, chain, version, base version, stated operation, the notes' sections and references, the rule's and the base's code and parameters, `change_kind`, the recorded score. The seed of a chain (no agent) and versions that are not scored (failed, cut) are skipped. |
| `rate.py` | Rates every item with one model behind an OpenAI-compatible endpoint: the rulebook as the system message, the item in its frame as the user message, temperature 0, guided JSON when the server takes it. Every label is checked against the rulebook, "none of these" only on its own; an invalid answer is asked again, up to 3 times. Records the model, the rulebook hash, the raw answers and token counts; resumable; the key is never printed. |
| `references.py` | Resolves the works the notes cite: each is looked up in OpenAlex, then Crossref (only the citation string is sent, a generic User-Agent, one request a second), cached, and variants of one work are merged; `references.tsv`, `works.json`, and the citation table per experiment and mode (`citations.tsv`, `citations.md`: the share of versions whose notes list each work, and the share that name any source). Runs locally. |
| `aggregate.py` | `labels.tsv` (a row per version: `change_kind`, operation, each model's rule and change features and the majority sets, the consistency check) and `agreement.md`/`agreement.json` (per feature, for rule and change items apart: pairwise agreement, Cohen's kappa, confusion, Fleiss' kappa; overall per item kind: pooled Fleiss' kappa, the mean of the features' kappas, exact feature-set agreement; the consistency rate: for rated changes, whether the features in which the base's and the version's majority rule features differ are among the majority change features). |
| `sample.py` | A stratified random sample of items (by item kind, model of origin, mode, majority features; fixed seed) as JSON for the human check page, with the message each rater received. |
