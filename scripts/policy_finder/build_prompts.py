"""Assemble the open-weight path's agent prompts from their blocks.

The blocks are in scripts/policy_finder/prompts/: the shared core (core.md),
a setting block (setting_exp2.md, setting_exp1.md), a mode block
(mode_zero_shot.md, mode_one_change.md), the technical reference
(reference.md) and the start message (start_message.md, printed in the
supplement only: pipeline.py sends it). Each block's leading HTML comment is
a note for the editor and is dropped.

For every mode and setting this writes to prompts/built/:
  - `<mode>-<setting>.md`: the OpenCode agent definition, a frontmatter and
    the body: the core with `{{setting}}` replaced by the setting block and
    `{{mode}}` by the mode block;
  - `reference-<mode>-<setting>.md`: the reference, which
    export_instance.py writes into the agent's folder.
In the core and the reference, a part between `<!-- only: X -->` and
`<!-- end -->` is kept only for mode or setting X (the core holds the full,
one-change prompt and marks what the zero-shot prompt leaves out). The build
fails unless the core states the tool budget the runner enforces
(opencode_run.TOOL_BUDGET, TOOL_WARN).
OpenCode's tool names are lower-case, so "the Edit tool" is written "the
edit tool" (OPENCODE_WORDING). The handover path's definitions under
.claude/agents/ are not made here.

The built files are committed; a test fails when they differ from a fresh
build (`--check`).

Usage:
    python scripts/policy_finder/build_prompts.py [--check]
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opencode_run import TOOL_BUDGET, TOOL_WARN  # noqa: E402

BLOCKS = Path(__file__).resolve().parent / "prompts"
BUILT = BLOCKS / "built"
MODES = ("zero_shot", "one_change")
SETTINGS = ("exp2", "exp1")
#: The frontmatter's description, by setting (OpenCode shows it in its agent
#: list, not to the model)
DESCRIPTION = {
    "exp2": "the two-group public goods game with switching",
    "exp1": "the one-group public goods game",
}
#: Claude Code's tool names in the blocks, as OpenCode names them
OPENCODE_WORDING = ((re.compile(r"the(\s+)Edit(\s+)tool"), r"the\1edit\2tool"),)
ONLY = re.compile(r"<!-- only: (\w+) -->(.*?)<!-- end -->", re.S)


class BuildError(Exception):
    pass


def block(name):
    """A block's text without its leading HTML comment (one line, which may
    quote markers such as `<!-- end -->`)."""
    text = (BLOCKS / f"{name}.md").read_text().lstrip()
    if text.startswith("<!--"):
        first, _, text = text.partition("\n")
        if not first.rstrip().endswith("-->"):
            raise BuildError(f"{name}.md: the leading comment must be one line")
    return text.lstrip()


def only(text, mode, setting, what):
    """`text` with the parts for other modes and settings dropped: a part on
    lines of its own with its marker lines, an inline part with its markers."""
    keep = {mode, setting}
    for found in ONLY.finditer(text):
        if found.group(1) not in set(MODES) | set(SETTINGS):
            raise BuildError(f"{what}: unknown part `only: {found.group(1)}`")

    def part(m):
        return m.group(2) if m.group(1) in keep else ""

    text = re.sub(r"(?m)^<!-- only: (\w+) -->\n(.*?)^<!-- end -->\n", part, text,
                  flags=re.S)
    text = ONLY.sub(part, text)
    if "<!--" in text:
        raise BuildError(f"{what}: a marker is left: {text[text.index('<!--'):][:80]!r}")
    return re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"


def body(mode, setting):
    """The agent definition's body for `mode` and `setting`."""
    text = block("core")
    for mark in ("{{setting}}", "{{mode}}"):
        if text.count(mark) != 1:
            raise BuildError(f"core.md must hold {mark} once")
    text = text.replace("{{setting}}", block(f"setting_{setting}").strip())
    text = text.replace("{{mode}}", block(f"mode_{mode}").strip())
    # the numbers the runner enforces (opencode_run.TOOL_BUDGET, TOOL_WARN)
    for stated in (f"You have {TOOL_BUDGET} tool calls", f"when {TOOL_WARN} are left"):
        if stated not in text:
            raise BuildError(f"core.md must state the tool budget: {stated!r}")
    return only(text, mode, setting, "core.md")


def reference(mode, setting):
    """The reference for `mode` and `setting`."""
    text = only(block("reference"), mode, setting, "reference.md")
    return opencode_wording(text, f"reference-{mode}-{setting}")


def opencode_wording(text, what):
    for pattern, replacement in OPENCODE_WORDING:
        text, n = pattern.subn(replacement, text)
        if not n:
            raise BuildError(f"{what} no longer says {pattern.pattern!r}")
    return text


def definition(mode, setting):
    task = "from scratch" if mode == "zero_shot" else "by one change to an earlier version"
    description = (f"Designs a manager's punishment rule for {DESCRIPTION[setting]}, "
                   f"{task}.")
    return f"---\ndescription: {description}\nmode: primary\n---\n\n{body(mode, setting)}"


def build():
    """{path under BUILT: text} for every mode and setting."""
    out = {}
    for mode in MODES:
        for setting in SETTINGS:
            out[f"{mode}-{setting}.md"] = definition(mode, setting)
            out[f"reference-{mode}-{setting}.md"] = reference(mode, setting)
    return out


def stale():
    """The built files that differ from a fresh build, or are missing or extra."""
    fresh = build()
    have = {p.name for p in BUILT.glob("*.md")} if BUILT.is_dir() else set()
    return sorted(
        name for name in set(fresh) | have
        if name not in have or name not in fresh
        or (BUILT / name).read_text() != fresh[name])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="only report built files that are out of date")
    args = ap.parse_args()
    if args.check:
        names = stale()
        for name in names:
            print(f"out of date: {BUILT / name}", file=sys.stderr)
        sys.exit(1 if names else 0)
    BUILT.mkdir(exist_ok=True)
    for name, text in build().items():
        (BUILT / name).write_text(text)
        print(BUILT / name)


if __name__ == "__main__":
    main()
