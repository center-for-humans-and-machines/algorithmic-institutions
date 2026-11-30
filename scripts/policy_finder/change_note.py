"""The notes check of the open-weight path (check_instance.sh, pipeline.py).

A version is accepted by two hard facts (docs/plans/policy-finder-slim-setup.md):
its notes use the template of its mode, and its rule passes validate-rule.
This checks the first: the mode's required headings
(scripts/policy_finder/prompts/core.md and mode_one_change.md), each an exact
line, in order, each followed by some text before the next. Nothing else:
what a section says (one change, a base version, a paper) is looked at after
the fact, not here. Other headings may come between. Known and accepted: a
heading with trailing whitespace passes.

The mode: a single-idea instance's version 2 on is one change (Explorations,
Findings, Change, Rule, Rationale, References); any other version, a zero-shot rule or
the seed, is a first version (the same without Change).

Usage (the notes on stdin; exit 1 with the reasons):
    python3 scripts/policy_finder/change_note.py --conf <instance file>
"""

import argparse
import json
import sys

HEADINGS = {
    "zero_shot": ("## Explorations", "## Findings", "## Rule", "## Rationale",
                  "## References"),
    "one_change": ("## Explorations", "## Findings", "## Change", "## Rule",
                   "## Rationale", "## References"),
}


def prompt_mode(conf):
    """The prompt mode of an instance version: one_change or zero_shot."""
    if conf.get("mode") == "single_idea" and int(conf.get("version", 1)) > 1:
        return "one_change"
    return "zero_shot"


def check_notes(text, conf):
    """Why the notes do not use the template of `conf`'s version: [] if they do."""
    headings = HEADINGS[prompt_mode(conf)]
    lines = [line.rstrip() for line in text.splitlines()]
    at, start = [], 0
    for heading in headings:
        try:
            at.append(lines.index(heading, start))
        except ValueError:
            where = f", after '{headings[len(at) - 1]}'" if at else ""
            return [f"no section '{heading}'{where} (needed, in order: "
                    + ", ".join(headings) + ")"]
        start = at[-1] + 1
    reasons = []
    for i, heading in enumerate(headings):
        end = at[i + 1] if i + 1 < len(at) else len(lines)
        body = lines[at[i] + 1:end]
        if not any(line.strip() and not line.startswith("#") for line in body):
            reasons.append(f"the section '{heading}' is empty")
    return reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--conf", required=True, help="the instance file")
    args = ap.parse_args()
    with open(args.conf) as f:
        conf = json.load(f)
    sys.stdin.reconfigure(errors="replace")  # not UTF-8: checked all the same
    reasons = check_notes(sys.stdin.read(), conf)
    for reason in reasons:
        print(reason)
    sys.exit(1 if reasons else 0)


if __name__ == "__main__":
    main()
