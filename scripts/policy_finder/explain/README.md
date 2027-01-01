# The rules in words for participants

One condition of the experiment shows participants the rule as text. `explain.py` asks one
model (GLM-5.3) to describe every rule of a labelling run (`versions.jsonl` of
`../labeling/collect.py`) in 10 styles, each once with the fitted parameter values in the
text and once without any value: 20 texts per rule, one request each, temperature 0.

- `prompts.json`: the shared text, the two value instructions (`with_values`,
  `without_values`), the game as participants know it per setting, and the 10 style
  instructions. Every text carries the file's hash; an edit means writing all texts again.
- The words follow the design document of Experiment 2 (`experiment_2/docs/exp2_design.md`
  on S3): governor, group members, contribution, punishment tokens, common pool. The oTree
  app itself was not available when the prompts were written; check the words against its
  screens before a text is used.
- The fitted values are the `best` of each version's final sweep
  (`<run folder>/chains/<chain>/versions/<stem>/sims/sweep/final/sweep.json`), shown to the
  model with 4 significant digits.
- `infra/dais/explain.slurm.sh` serves the model and runs `explain.py`; its header has the
  submit lines. Texts: `<labelling scratch>/explain/<model tag>.<i>of<n>.jsonl`, one line
  per text (`id` = `<version id>#<variant>#<style>`, `text`, `prompt`, `valid`).

The model can get a number or a round wrong. Only the texts of the selected two-group rule
were checked against the code; see the tab "Rule in words" of the manuscript draft.
