"""change_note.py: the open-weight notes check, the template only."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "policy_finder/change_note.py"
SPEC = importlib.util.spec_from_file_location("change_note", SCRIPT)
cn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cn)

ONE_CHANGE = {"mode": "single_idea", "version": 3}


def notes(headings, text="Some text."):
    return "# pf-x\n\n" + "".join(f"{h}\n\n{text}\n\n" for h in headings)


@pytest.mark.parametrize("conf, mode", [
    ({}, "zero_shot"),
    ({"mode": "single_idea", "version": 1}, "zero_shot"),  # the seed
    (ONE_CHANGE, "one_change"),
])
def test_the_template_of_each_version(conf, mode):
    assert cn.prompt_mode(conf) == mode
    assert cn.check_notes(notes(cn.HEADINGS[mode]), conf) == []


def test_extra_headings_and_any_content_pass():
    """No content check: any operation, extra sections and subsections."""
    text = notes(cn.HEADINGS["one_change"]).replace(
        "## Rule", "## Aside\n\n### More\n\n- Operation: rewrite twice\n\n## Rule")
    assert cn.check_notes(text, ONE_CHANGE) == []


@pytest.mark.parametrize("edit, reason", [
    (lambda t: t.replace("## Change\n", ""), "no section '## Change'"),
    (lambda t: t.replace("## Findings", "## Key findings"), "no section '## Findings'"),
    (lambda t: t.replace("## Rule\n\nSome text.", "## Rule\n\n### Sub\n"),
     "the section '## Rule' is empty"),
    (lambda t: t.rsplit("Some text.", 1)[0], "the section '## References' is empty"),
    (lambda t: t.replace("## References\n", ""), "no section '## References'"),
])
def test_notes_that_fail(edit, reason):
    reasons = cn.check_notes(edit(notes(cn.HEADINGS["one_change"])), ONE_CHANGE)
    assert len(reasons) == 1 and reasons[0].startswith(reason)


def test_headings_out_of_order_fail():
    h = cn.HEADINGS["zero_shot"]
    assert cn.check_notes(notes([h[0], h[2], h[1], h[3]]), {})
