# `results/`: data → number → artefact

The policy-finder paper's figures, tables and numbers, built by a shallow DAG of five node
types. Edges only go downward. Ported from the results setup of `llm-strategic-tuning`
(branch `levin/results-skeleton-fig5`, `projects/coopbot/results/`), with table support
added.

| Node | Where | What | Run by |
|---|---|---|---|
| **generate** | `strands/<strand>/generate/<source>/` | raw sources: pulled from DAIS, or committed | `pull.py` of the node, or by hand as its `node.yml` says; never the runner |
| **preprocess** | `strands/<strand>/preprocess/<step>/` | sources → one tidy parquet frame with a pandera schema | `shared.run`, only when named |
| **unit** | `strands/<strand>/units/<unit>/` | one comparison → `output/stats.json` (in git), and `draw(ax, stats, cfg)` | `shared.run` |
| **figure** | `figures/<figure>/` | layout of unit panels; computes nothing | `shared.run` |
| **table** | `tables/<table>/` | layout of units' stats as rows; computes nothing | `shared.run` |

There is one strand, `search` (the policy-finder campaigns). A preprocess step or unit reads
only its own strand; figures and tables read units only. `shared/dag.py` enforces both
rules.

```
results/
  shared/     paths, dag, run (runner + provenance), inference, sources, style, panels,
              text, vocabulary, testing
  strands/search/generate/    reevaluation (DAIS, pull.py), proprietary_reference
                              (committed), labels (the labelling's outputs, copied in),
                              winning_rules (the rule configs, read in place)
  strands/search/preprocess/  versions, chains, references, slices, proprietary, rules,
                              labels, agreement, citations, changes
  strands/search/units/       loop_vs_baselines, open_weight_vs_proprietary, exp1_vs_rl,
                              three_models, stopped_chain, features_over_changes,
                              changes_made, rater_agreement, works_cited, selected_rules
  figures/    fig2, si_fig_exp1, si_fig_changes
  tables/     table1_citations, si_table_agreement, box_selected_rules
  dag.json    every node and edge, generated
  data/       pulled sources and derived frames (git-ignored)
```

`UNITS.md` lists every unit, what it reads and where its numbers are used, and maps every
manuscript element (figure, table, group of results sentences) to its node and stats field.

## A node

Every node folder has a `node.yml` (`type`, a `description`, `inputs` as node ids,
`outputs`, optional `params`; a unit may say what it `awaits`; a generate node may be
`committed` in its folder or `in_repo`, read from the repository) and one module named after
its type:

| Module | Exposes |
|---|---|
| `preprocess.py` | `SCHEMA` (pandera) and `build(sources, params) -> DataFrame` |
| `unit.py` | `compute(frames, params) -> dict` and `draw(ax, stats, cfg)` |
| `figure.py` | `compose(units, params) -> Figure`; each unit comes with its `stats` and `draw` |
| `table.py` | `layout(units, params) -> DataFrame`, the table's rows as strings |
| `text.md.j2` (figures, tables) | caption and results sentences as a Jinja template over the units' `stats.json` (a table's template also gets `table`, the Markdown table); rendered to `output/<name>.md` with every build. A missing field fails |

The runner loads frames (checked against the schema of the step that wrote them), writes
`stats.json`, saves figures (PDF and PNG preview), writes tables (`.md` with the rendered
text, and `.tex`), and records provenance, so node code holds only the analysis or the
layout. Committed: each unit's `stats.json`, each figure's PNG and rendered `.md`, each
table's `.md`, and every provenance record; not the PDFs, the `.tex` or anything under
`data/`. The manuscript text is copied from the rendered `.md` files.

A unit whose sources do not exist yet (the labelling) has `awaits` in its `node.yml`.
Until its frames or a committed `stats.json` exist it is pending: a figure draws an empty
panel that says so and renders the text with "Pending", and a table that needs it is
skipped.

## Running

From `results/`, with the repo's environment (`uv run`, Python 3.9):

```sh
uv run python strands/search/generate/reevaluation/pull.py       # DAIS -> data/search/runs
for s in versions chains references slices proprietary rules; do
  uv run python -m shared.run search/preprocess/$s; done           # sources -> frames
uv run python -m shared.run all                                    # units, figures, tables
uv run python -m shared.run figures/fig2                           # one target and its units
uv run python -m shared.run dag                                    # after editing a node.yml
uv run pytest                                                      # here
```

Once the labelling outputs exist (branch `handover-labeling`,
`scripts/policy_finder/labeling/`: `aggregate.py` and `references.py` with `--out-dir`),
copy `labels.tsv`, `agreement.json`, `references.tsv`, `works.json` and `citation_checks.tsv` to
`data/search/labels/`, then:

```sh
for s in labels agreement citations changes; do
  uv run python -m shared.run search/preprocess/$s; done
uv run python -m shared.run all
```

The runner resolves a target's upstream in topological order. Generate nodes and preprocess
steps are never run as dependencies: their outputs must exist. A unit is recomputed when its
derived frames are present; otherwise its committed `stats.json` is used, so figures and
tables build on a clone without data.

## Sources

- **The re-evaluation on DAIS** (`search/generate/reevaluation`). Every campaign of the
  open-weight runs was re-evaluated on common seeds (seed 100000; 15 slices of 2000 episodes
  in experiment 2, 45 in experiment 1). `pull.py` copies, read-only over ssh,
  `run_folders/<run>/reevaluate/<campaign>/{lineages,versions,references}.tsv,
  summary.json, slices.tsv` and `run_folders/<run>/campaign/<campaign>.rows.json` (the
  campaign's status of each version) for the runs listed in its `node.yml`, and records the
  source and each file's sha256 in `pulled.json` (committed). The same run folders are on
  S3 (`s3://chm-algorithmic-institutions/policy_finder/runs/<run>/`), but without
  `reevaluate/` (checked 2026-12-31); `pull.py --source s3` is there for when it is
  mirrored.
- **The proprietary-model campaigns** (`search/generate/proprietary_reference`), re-evaluated
  on the same seeds in November 2026; copied from the tag `open-weights-2026-11-29`
  (`docs/reports/policy_finder_reference_curves/`) and committed.
- **The labelling** (`search/generate/labels`), see above. `labels.tsv` and
  `agreement.json` are also in `docs/reports/labeling/glm53-ext-2026-12-31/`; all four files
  are on DAIS (`/dais/fs/scratch/levinb/policy-finder-labeling/glm53-ext-2026-12-31/labels/`)
  and S3 (`policy_finder/labels/glm53-ext-2026-12-31/labels/`).
- **The selected rules** (`search/generate/winning_rules`, `in_repo: true`): read in place
  from `configs/managers/rule_based/` (`docs/handover/winning_rules.md`). The test of
  `selected_rules` plays both rules (`aimanager.manager.rule`) on made-up histories and
  checks every stated fact.

## Provenance

- `dag.json`: nodes (id, type, strand, description, path, inputs, outputs) and edges. A test
  fails when it is stale.
- Each run writes `<output>.provenance.json` next to its output: node, time, git commit and
  dirty flag, params, sha256 of every input and output.
- `strands/search/generate/reevaluation/pulled.json`: where and when the DAIS files were
  pulled, with their hashes.

## Conventions

- Changes made = generation - 1: generation 1 of a chain is the starting rule, which never
  punishes. Figures and text count changes, versions keep their number (`-v<n>`).
- Comparisons on the common seeds are paired over the slices (`shared/inference.py`, scipy's
  paired t-test); the RL manager was re-evaluated on its own seeds, so comparisons with it
  are unpaired (standard errors in quadrature).
- Data values use the paper's words (`one_change`, `zero_shot`, `glm_5_3`, the rulebook's
  feature names); display labels are in `shared/vocabulary.py`.
- Two tests per unit: a synthetic frame with a known answer (the fake run folders and
  labelling outputs of `conftest.py`), and `shared.testing.assert_committed_stats_reproduced`,
  which skips while the frames are absent.
- Code style: Black and flake8 at 88 characters, as in `src/`.
