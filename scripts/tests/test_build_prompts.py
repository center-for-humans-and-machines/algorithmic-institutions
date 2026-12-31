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

def test_the_built_files_are_up_to_date():
    assert bp.stale() == [], "run python scripts/policy_finder/build_prompts.py"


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
