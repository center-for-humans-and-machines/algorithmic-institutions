# Review page: what changed in the policy finder since the handover

A single-file page for reviewing by hand what changed between the handover commit `324293f1` (2026-11-26) and `policy-finder-open-weights`, and for checking the AI-made coding of the agents' change notes.

- `index.html`: the built page. Five tabs: acceptance criteria, scoring pipeline, prompts and what the agent is given, the code book, and a check of 60 sampled coded changes. Opened as a file it keeps answers in the browser; published in CHM's artifact store it saves them per reviewer name through the site's responses function.
- `build_review_page.py`, `template.html`, `annotations.yml`, `sample.json`: the sources. Every diff is generated from git; the annotations are curated in `annotations.yml`. Rebuild with the project's Python: `.venv/bin/python build_review_page.py`. The build needs the refs named in the script and a local copy of the campaigns' notes and rule files (not in the repository; they are on DAIS).
- `coder_instruction.md`: the instructions the AI coder was given, as sent.
- `factcheck_report.md`: an independent check of the annotations against the code (2026-11-29), applied to `annotations.yml`; `annotations.before_factcheck.yml` is the version its line references point to.
- `change_inventory.md`: the inventory of changes the page was curated from.

The corrected annotations and the four items added after the fact-check have not had a second check.
