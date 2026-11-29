"""The labelling pipeline (scripts/policy_finder/labeling/): the rulebook's
categories, collecting versions, checking answers, the majority and kappas,
the sample, and reading and resolving references (HTTP mocked)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parents[1] / "policy_finder/labeling"
sys.path.insert(0, str(HERE))


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rate = load("rate")
collect = load("collect")
aggregate = load("aggregate")
references = load("references")
sample = load("sample")


def test_the_rulebook_names_its_categories():
    text, sha, dims = rate.load_rulebook()
    assert len(sha) == 64 and "## Label:" in text
    assert dims["change type"] == {
        "multi": False,
        "categories": ["new idea", "adjusted idea", "removed idea", "first rule"],
    }
    assert dims["rule features"]["multi"] is True
    assert "none of these" in dims["rule features"]["categories"]
    # every category is a top-level item: the examples below it are not
    assert not any("Example" in c for d in dims.values() for c in d["categories"])


@pytest.mark.parametrize(
    "text",
    [
        "## Label: a\n\n- **x**: one.\n- **y**: two.\n",  # no "Choose ..." line
        "## Label: a\n\nChoose one.\n\n- **x**: one.\n",  # one category
        "## Label: a\n\nChoose one.\n\n- **x**: one.\n- **x**: two.\n",
        "## Task\n\n- **x**: one.\n",  # no dimension
    ],
)
def test_a_malformed_rulebook_is_refused(text):
    with pytest.raises(ValueError):
        rate.parse_rulebook(text)


DIMS = {
    "kind": {"multi": False, "categories": ["a", "b", "c"]},
    "features": {"multi": True, "categories": ["x", "y"]},
}


def test_answers_are_checked_against_the_categories():
    good = {"kind": "a", "features": ["x", "y"], "references": ["Fehr 2000"]}
    assert rate.validate(good, DIMS) == []
    assert rate.validate({"kind": "a", "features": ["x"]}, DIMS) == []
    assert rate.validate({"kind": "d", "features": ["x"]}, DIMS)
    assert rate.validate({"kind": "a", "features": []}, DIMS)
    assert rate.validate({"kind": "a", "features": ["x", "x"]}, DIMS)
    assert rate.validate({"kind": "a", "features": ["x"], "other": 1}, DIMS)
    assert rate.parse_answer('Sure:\n```json\n{"kind": "a"}\n```') == {"kind": "a"}
    assert rate.parse_answer("no json") is None


VERSION = {
    "id": "c/pf-x-1-v2",
    "chain": "pf-x-1",
    "mode": "one-change",
    "sections": {
        "Explorations": "long",
        "Change": "- Base version: pf-x-1\n- Operation: add",
        "Rule": "r",
        "Rationale": "Builds on pf-x-1-v3.",
    },
    "code": "punishment = c * 0",
}


def test_the_user_message_has_the_rated_sections_only_and_no_chain_name():
    message = rate.user_message(VERSION)
    assert "## Change" in message and "## Rationale" in message
    assert "Explorations" not in message and "long" not in message
    assert "punishment = c * 0" in message
    assert "pf-x-1" not in message
    assert "Base version: version 1" in message and "version 3" in message


class FakeClient:
    model = "m"
    guided = True

    def __init__(self, answers):
        self.answers, self.seen = list(answers), []

    def chat(self, messages, schema):
        self.seen.append(messages)
        usage = {"prompt_tokens": 10, "completion_tokens": 5}
        message = {"content": self.answers.pop(0)}
        return {
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": usage,
        }


def test_an_invalid_answer_is_asked_again_with_its_reasons():
    client = FakeClient(
        [
            '{"kind": "z", "features": ["x"]}',
            '{"kind": "b", "features": ["y"], "references": []}',
        ]
    )
    record = rate.rate(client, VERSION, "rules", "sha", DIMS)
    assert record["valid"] and record["attempts"] == 2
    assert record["labels"] == {"kind": "b", "features": ["y"]}
    assert "'z' is not one of" in client.seen[1][-1]["content"]
    assert record["usage"]["prompt_tokens"] == 20
    client = FakeClient(["nonsense"] * 3)
    record = rate.rate(client, VERSION, "rules", "sha", DIMS)
    assert not record["valid"] and record["attempts"] == 3 and record["labels"] is None


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_collect_reads_the_run_folder_and_skips_the_seed(tmp_path):
    camp = {
        "generations": [
            {"index": 1, "members": [{"name": "pfsoc-exp2-m-1", "version": 1}]},
            {"index": 2, "members": [{"name": "pfsoc-exp2-m-1", "version": 2}]},
        ]
    }
    write(tmp_path / "campaign/dais-one-change-exp2.json", json.dumps(camp))
    write(tmp_path / "campaign/dais-one-change-exp2.rows.json", "[]")
    wt = tmp_path / "worktrees"
    write(
        wt / "pfsoc-exp2-m-1.state.json", json.dumps({"status": "scored", "data": {}})
    )
    run = {"models": ["local/org/Model-X"], "accepted": True}
    state = {
        "status": "scored",
        "data": {"agent_runs": [run], "score": {"pool": 64.2, "pool_se": 1.5}},
    }
    write(wt / "pfsoc-exp2-m-1-v2.state.json", json.dumps(state))
    notes = (
        "# pfsoc-exp2-m-1-v2\n\n## Explorations\n\n1. a\n\n## Change\n\n"
        "- Base version: pfsoc-exp2-m-1\n- Operation: add\n\n## Rule\n\nR\n\n"
        "## Rationale\n\nWhy.\n"
    )
    write(wt / "pfsoc-exp2-m-1/notes/policy_finder/pfsoc-exp2-m-1-v2.md", notes)
    rule = {
        "params": {"k": {"definition": "a factor", "type": "float"}},
        "sweep_config": {"k": [0, 1]},
        "code": "punishment = k * c\n",
    }
    write(
        wt / "pfsoc-exp2-m-1/configs/managers/rule_based/pfsoc-exp2-m-1-v2.yml",
        yaml.safe_dump(rule),
    )
    (record,) = collect.collect(tmp_path)
    assert record["id"] == "dais-one-change-exp2/pfsoc-exp2-m-1-v2"
    assert (record["mode"], record["setting"], record["version"]) == (
        "one-change",
        "exp2",
        2,
    )
    assert (record["base_version"], record["operation"]) == (1, "add")
    assert record["origin_model"] == "org/Model-X"
    assert record["sections"]["Rationale"] == "Why."
    assert record["params"]["k"]["range"] == [0, 1]
    assert (record["score"], record["code"]) == (64.2, "punishment = k * c\n")


def test_majority_and_kappas():
    assert aggregate.majority(["a", "a", "b"]) == "a"
    assert aggregate.majority(["a", "b", "c"]) is None
    assert aggregate.majority(["a", None, None]) is None
    assert aggregate.cohen_kappa(list("aabb"), list("abbb")) == pytest.approx(0.5)
    rows = [list("aaa"), list("aab"), list("bbb"), list("abb")]
    assert aggregate.fleiss_kappa(rows) == pytest.approx(1 / 3)
    assert aggregate.fleiss_kappa([list("aaa"), list("bbb")]) == pytest.approx(1)


def test_aggregate_writes_majorities_and_agreement(tmp_path):
    book = tmp_path / "rulebook.md"
    book.write_text(
        "## Label: kind\n\nChoose one.\n\n- **a**: A.\n- **b**: B.\n\n"
        "## Label: features\n\nChoose all that apply.\n\n"
        "- **x**: X.\n- **y**: Y.\n"
    )
    _, sha, _ = rate.load_rulebook(book)
    given = {
        "r1": [("a", ["x"]), ("a", ["x", "y"])],
        "r2": [("a", ["x"]), ("b", ["y"])],
        "r3": [("b", ["y"]), None],
    }
    paths = []
    for rater, answers in given.items():
        lines = [
            {
                "id": f"v{i}",
                "model": rater,
                "rulebook_sha": sha,
                "valid": a is not None,
                "labels": a and {"kind": a[0], "features": a[1]},
            }
            for i, a in enumerate(answers)
        ]
        lines.append({**lines[0], "rulebook_sha": "old", "labels": None})
        paths.append(tmp_path / f"{rater}.jsonl")
        paths[-1].write_text("".join(json.dumps(x) + "\n" for x in lines))
    versions = [{"id": "v0"}, {"id": "v1"}]
    rows, results, _ = aggregate.aggregate(versions, paths, book)
    assert rows[0]["kind [majority]"] == "a" and rows[0]["features [majority]"] == "x"
    assert rows[1]["kind [majority]"] is None  # a and b, the third invalid
    assert rows[1]["features [majority]"] == "y"
    assert rows[0]["features [r1]"] == "x"
    pair = results["kind"]["pairs"][0]
    assert pair["raters"] == ["r1", "r2"] and pair["n"] == 2
    assert pair["confusion"] == {"a | a": 1, "a | b": 1}
    assert results["kind"]["fleiss"]["n"] == 1
    assert "features: y" in results
    assert "Fleiss" in aggregate.report_md(results, sha)


def test_the_sample_is_stratified_and_fixed_by_its_seed():
    rows = [
        {"id": f"v{i}", "origin_model": m, "mode": "zero-shot", "k [majority]": lab}
        for i, (m, lab) in enumerate([("A", "a")] * 5 + [("B", "")] * 3)
    ]
    drawn = sample.draw(rows, "k", 2, seed=1)
    assert set(drawn) == {("A", "zero-shot", "a"), ("B", "zero-shot", "none")}
    assert all(len(v) == 2 for v in drawn.values())
    assert drawn == sample.draw(list(reversed(rows)), "k", 2, seed=1)


def test_reference_lines_are_read_from_the_rationale():
    text = (
        "Because.\n\nReference: Fehr and Gächter, 2000, Cooperation and "
        "punishment\n- Reference: Ostrom, 1990, Governing the commons\n"
    )
    assert references.note_references(text) == [
        "Fehr and Gächter, 2000, Cooperation and punishment",
        "Ostrom, 1990, Governing the commons",
    ]
    assert references.note_references("Why.\n\nReference: none\n") == []
    assert references.note_references("No references here.") is None


def test_rater_citations_count_when_two_of_three_agree():
    given = {
        0: [
            "Fehr, E. & Gächter, S. (2000). Cooperation and punishment in public "
            "goods experiments",
            "Smith 1999 A paper only one rater saw",
        ],
        1: ["E. Fehr and S. Gaechter, 2000, Cooperation and punishment"],
        2: [],
    }
    (kept,) = references.rater_references(given)
    assert kept.startswith("Fehr, E.")  # the longest of the agreeing strings


def test_lookup_merges_variants_and_caches(tmp_path, monkeypatch):
    work = {
        "id": "https://openalex.org/W1",
        "doi": "https://doi.org/10.1257/AER.90.4.980",
        "display_name": "Cooperation and Punishment in Public Goods Experiments",
        "publication_year": 2000,
        "authorships": [
            {"author": {"display_name": "Ernst Fehr"}},
            {"author": {"display_name": "Simon Gächter"}},
        ],
    }
    calls = []

    def fake_get(url):
        calls.append(url)
        if "openalex" in url and "Cooperation" in url:
            return {"results": [work]}
        if "openalex" in url:
            return {"results": []}
        return {"message": {"items": []}}

    monkeypatch.setattr(references, "http_get_json", fake_get)
    citations = [
        "Fehr and Gächter, 2000, Cooperation and punishment in public goods "
        "experiments",
        "Fehr, E., Gaechter, S. (2000). Cooperation and Punishment in Public Goods "
        "Experiments. AER.",
        "Nobody, 2021, A work that does not exist anywhere",
    ]
    cache = tmp_path / "cache.json"
    found = references.resolve(citations, cache)
    a, b, c = (found[x] for x in citations)
    assert a["found"] and a["doi"] == "10.1257/aer.90.4.980" and a["year"] == 2000
    assert references.work_key(a, citations[0]) == references.work_key(b, citations[1])
    assert not c["found"]
    assert all("User-Agent" not in u and "mailto" not in u for u in calls)
    n = len(calls)
    assert references.resolve(citations, cache) == found and len(calls) == n
