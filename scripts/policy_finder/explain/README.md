# The selected rule in words for participants

One condition of the experiment shows participants the rule as text. The text is for the
selected two-group rule only (`pfoc-exp2-glm53-high-ext-1-v19`).

- `prompt.txt`: the prompt as sent, with the rule's fitted values and code. The words
  follow the instructions of the oTree app (stage 3); "period" and "closing round" are
  names given here, the app has none.
- `sample.py`: one request to a model on OpenRouter for a given seed. A seed does not
  reproduce a text: OpenRouter routes each request to one of several providers.
- `docs/reports/labeling/glm53-ext-2026-12-31/rule_in_words_sample.jsonl`: the ten texts
  written from the prompt (GLM-5.3 as `z-ai/glm-5.3`, high reasoning effort, temperature
  0.7, seeds 1 to 10), each with its check against the code and the provider that served
  it. Sample 9 is the selected text (`selected: true`); it is also in the tab "Rule in
  words" of the manuscript draft.

The prompt was revised several times, with a batch of ten texts each; only the last batch
is kept. The checks are Claude's; no person has checked the texts yet.
