# Review page: what the slimmed policy finder still changes since the handover

A single-file page for reviewing by hand the delta between the handover commit `324293f1` (2026-11-26) and `5dc09f7a` on `policy-finder-dais-review` (draft PR #263), after the slimming of `docs/plans/policy-finder-slim-setup.md`, up to the PR's last two commits (`befef467`, a References section in the notes; `5dc09f7a`, acceptance validates the rule in the simulations' image on DAIS).

- `index.html`: the built page. Four tabs: what decides that a version counts, the scoring and re-evaluation, what the agent is given (with the full one-change prompt and the handover definition side by side), and the handover path (its gates, the comparing test, the known differences). Opened as a file it keeps answers in the browser; published in CHM's artifact store it saves them per reviewer name through the site's responses function.
- `build_review_page.py`, `template.html`, `annotations.yml`: the sources. Every diff, excerpt and side-by-side text is generated from git; the annotations are curated in `annotations.yml`. Rebuild with the project's Python: `.venv/bin/python build_review_page.py`. The build needs the refs it names (`324293f1`, `5dc09f7a`, `origin/policy-finder/pf-20261104-12` for one example file).

The earlier version of this page (the full delta of `policy-finder-open-weights`, the code book and a check of 60 coded changes) is on branch `policy-finder-review-page`. The idea analysis belongs to the earlier runs and will be redone after the rerun.
