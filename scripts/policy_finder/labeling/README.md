# Labelling the policy-finder versions

Every agent version of a campaign is labelled after the fact by three open-weight models (DeepSeek-V4.1-Flash, Hy4, GLM-5.3), each rating every version on its own. The paper reports the majority label and the agreement; a stratified sample is checked by hand.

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
python scripts/policy_finder/labeling/references.py --versions versions.jsonl \
  --ratings ratings/*.jsonl --out-dir labels/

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
| `rulebook.md` | What the raters are told, sent word for word as the system message and printed in the supplement. Its `## Label: <name>` sections are the dimensions, each with "Choose one." or "Choose all that apply." and its categories as `- **<name>**: <definition>` items; `rate.py` reads the categories from there. Any edit changes its hash, and versions are rated again. |
| `collect.py` | Gathers the versions of a run folder (`<PF_RUNS>/campaign/*.json`, the state files, the notes and rules in the worktrees) into one JSONL: campaign, mode, setting, chain, version, base version, the notes' sections, the rule's code and parameters, the recorded score. The seed of a chain (no agent) is skipped. |
| `rate.py` | Rates every version with one model behind an OpenAI-compatible endpoint: the rulebook as the system message, the version's Change, Rule and Rationale and its code as the user message (`RATED_SECTIONS`), temperature 0, guided JSON when the server takes it. Every label is checked against the rulebook; an invalid answer is asked again, up to 3 times. Records the model, the rulebook hash, the raw answers and token counts; resumable; the key is never printed. |
| `references.py` | The works each version cites: from the Rationale's `Reference:` lines, or else the citations at least two of three raters give. Each is looked up in OpenAlex, then Crossref (only the citation string is sent, a generic User-Agent, one request a second), cached, and variants of one work are merged. Runs on the Mac. |
| `aggregate.py` | `labels.csv` (a row per version: each model's labels and the majority) and `agreement.md`/`agreement.json` (pairwise agreement, Cohen's kappa and confusion tables, Fleiss' kappa over the three). |
| `sample.py` | A stratified random sample (by model of origin, mode, majority label; fixed seed) as JSON for the human check page. |
