# Labels of the extended GLM-5.3 run (2026-12-31)

Every scored agent version of the extended GLM-5.3 run, labelled by three raters
with `scripts/policy_finder/labeling/` (rulebook sha256 `1955773b782d`), and the
works the agents cite.

| Run folder (DAIS `policy-finder-agents/run_folders/`) | Campaign | Versions | Rated changes | First punishment | Values only | First rule |
|---|---|---|---|---|---|---|
| `glm53-ext-oc20x20-exp2-2026-12-26` | dais-one-change-exp2 | 400 | 370 | 20 | 10 | 0 |
| `glm53-ext-oc20x20-exp1-2026-12-26` | dais-one-change-exp1 | 383 | 324 | 20 | 39 | 0 |
| `glm53-ext-zs20-2026-12-26` | dais-zero-shot-exp1 | 20 | 0 | 0 | 0 | 20 |
| `glm53-ext-zs20-2026-12-26` | dais-zero-shot-exp2 | 20 | 0 | 0 | 0 | 20 |

823 rule items and 694 change items, 1517 items per rater. Left out: the seeds, and
in experiment 1 chain 5 (cut on 2026-12-31) its failed versions 4-6 and 8-14 (no
rule), version 15 (cut mid-run) and 16-21 (never started).

Raters (DAIS jobs, reasoning effort high, temperature 0, guided JSON): DeepSeek-V4.1-Flash-1017
(job 1254923), GLM-5.3 (job 1254924, 20 requests at once), Mistral-5-Flash
(`mistralai/NemoChonk-Flash-422B-A24B-Preview`, job 1255370; 1254925 failed at server
start on daisg101). Every item got a valid answer from every rater. This is the second
rating: the first (jobs 1252887 to 1252889, rulebook `0c62c004b4ec`) had a "preliminary"
note in the rulebook, which Levin had removed on 2026-12-31; its ratings stay in the
ratings files and its tables in `labels_first_rulebook/` on DAIS and S3, unused. GLM-5.3 rates its own rules: raters see code only, chain
names masked.

Files:

- `labels.tsv`: one row per version, each rater's rule and change features, the
  majority sets, the consistency check.
- `agreement.md`, `agreement.json`: overall and per feature, rule and change items
  apart: pairwise agreement, Cohen's kappa, Fleiss' kappa.
- `citations.md`, `citations.tsv`: per experiment and mode, the share of versions
  (changes, in the one-change chains) whose notes list each work, and the share
  that name any source.

The citations were resolved with Crossref and OpenAlex (the anonymous OpenAlex
budget ran out during the first run; the lookup was completed on 2026-12-31
after its reset). Citations found nowhere (64 of 187 works) are kept as
unresolved strings and counted by their normalised text.

`rule_in_words_sample.jsonl` holds the ten texts of the selected two-group rule in words
for participants, with their checks (`scripts/policy_finder/explain/README.md`).

`citation_checks.tsv` is a hand check of the citations (2027-01-01, by Claude from its
knowledge of the literature, with web searches for eight uncertain titles; not yet
checked by a person). It covers every citation no database matched (64) and every
matched citation whose cited title differs from the matched record's (screened from
the 155 matched with a similarity below 0.95). Classes: `real` (the work exists as
cited; a comment, an edition or a review record kept it from matching), `altered_title`
(authors and year of a real paper, the title changed or partly made up),
`untraceable` (no such publication found) and `fragment` (part of a broken line,
not a citation). Matched citations not in the file count as real. The counts are in
the unit `works_cited` (`checked`).

Full outputs (versions.jsonl, the raw ratings, references.tsv, works.json, the
lookup cache, sample.json for the human check, the job logs):
`s3://chm-algorithmic-institutions/policy_finder/labels/glm53-ext-2026-12-31/`;
on DAIS `/dais/fs/scratch/levinb/policy-finder-labeling/glm53-ext-2026-12-31/`.
The commands: `scripts/policy_finder/labeling/README.md`.
