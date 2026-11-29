"""build_prompts.py: the open-weight prompts, assembled from their blocks."""

import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "policy_finder"
sys.path.insert(0, str(HERE))
import build_prompts as bp  # noqa: E402
import change_note  # noqa: E402
import opencode_run  # noqa: E402

#: The assembled drafts Levin reviewed (branch policy-finder-short-prompts,
#: 3b3aa902): the build must reproduce them word for word
ASSEMBLED = Path(__file__).resolve().parent / "fixtures/assembled_prompts"


def test_the_built_files_are_up_to_date():
    assert bp.stale() == [], "run python scripts/policy_finder/build_prompts.py"


@pytest.mark.parametrize("mode", bp.MODES)
@pytest.mark.parametrize("setting", bp.SETTINGS)
def test_the_build_reproduces_the_reviewed_drafts(mode, setting):
    draft = (ASSEMBLED / f"assembled_{setting}_{mode}.md").read_text()
    assert draft.startswith("<!-- assembled draft prompt")
    assert bp.body(mode, setting) == draft.split("\n", 1)[1].lstrip("\n")


@pytest.mark.parametrize("mode", bp.MODES)
def test_the_prompt_agrees_with_the_check_and_the_runner(mode):
    body = bp.body(mode, "exp2")
    template = body.split("```markdown\n", 1)[1].split("```", 1)[0]
    headings = tuple(line for line in template.splitlines() if line.startswith("## "))
    assert headings == change_note.HEADINGS[mode]
    assert f"You have {opencode_run.TOOL_BUDGET} tool calls" in body
    assert f"when {opencode_run.TOOL_WARN} are left" in body
    reference = bp.reference(mode, "exp2")
    assert "the edit tool" in reference and "Edit tool" not in reference
    assert ("## Earlier versions" in reference) == (mode == "one_change")
    assert not re.search(r"<!--|\{\{", body + reference)
