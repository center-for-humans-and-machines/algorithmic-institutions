"""The labelling pipeline (scripts/policy_finder/labeling/): the rulebook's
categories, collecting versions and their change kind, what a rater sees,
checking answers, majorities, kappas and the consistency check, the sample,
and reading and resolving references (HTTP mocked)."""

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
    assert list(dims) == ["features"] and dims["features"]["multi"] is True
    cats = dims["features"]["categories"]
    assert cats[0] == "fixed standard" and cats[-1] == rate.NONE
    # the examples below a category and the Task's bold items are not categories
    assert not any("Example" in c or "rule" in c for c in cats)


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


DIMS = {"features": {"multi": True, "categories": ["x", "y", rate.NONE]}}


def test_answers_are_checked_against_the_categories():
    assert rate.validate({"features": ["x", "y"]}, DIMS) == []
    assert rate.validate({"features": [rate.NONE]}, DIMS) == []
    assert rate.validate({"features": ["x", rate.NONE]}, DIMS)  # not on its own
    assert rate.validate({"features": ["z"]}, DIMS)
    assert rate.validate({"features": []}, DIMS)
    assert rate.validate({"features": ["x", "x"]}, DIMS)
    assert rate.validate({"features": ["x"], "references": []}, DIMS)
    assert rate.parse_answer('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert rate.parse_answer("no json") is None


BASE_CODE = "# the base\npunishment = slope * th.relu(target - c[..., -1])\n"
CODE = (
    "# pf-x-1-v2: the base plus a stop round\n"
    "punishment = slope * th.relu(target - c[..., -1])\n"
    "punishment = punishment * (t < stop)\n"
)
PARAMS = {"slope": {"type": "float", "definition": "per point", "range": [0, 1]}}
VERSION = {
    "id": "c/pf-x-1-v2",
    "chain": "pf-x-1",
    "change_kind": "rated",
    "sections": {"Rationale": "secret notes"},
    "code": CODE,
    "params": {**PARAMS, "stop": {"type": "int", "definition": "", "range": [0, 24]}},
    "base_code": BASE_CODE,
    "base_params": PARAMS,
}


def test_a_rater_sees_the_rule_and_the_diff_and_no_names():
    rule, change = rate.items_of(VERSION)
    assert (rule["id"], change["id"]) == ("c/pf-x-1-v2#rule", "c/pf-x-1-v2#change")
    assert rule["message"].startswith("This is a rule")
    assert "slope (float, range [0, 1]): per point" in rule["message"]
    assert "punishment * (t < stop)" in rule["message"]
    lines = change["message"].splitlines()
    assert lines[0].startswith("This is a change")
    assert "+  stop (int, range [0, 24]): " in lines
    assert "+  punishment = punishment * (t < stop)" in lines
    assert "-  # the base" in lines
    assert "   punishment = slope * th.relu(target - c[..., -1])" in lines
    for item in (rule, change):
        assert "pf-x-1" not in item["message"] and "secret" not in item["message"]
    assert "version 2: the base" in rule["message"]
    assert len(rate.items_of({**VERSION, "change_kind": "first rule"})) == 1


def test_a_short_base_version_is_read():
    change = "- Base version: v9 (score 1)\n- Operation: add\n"
    assert collect.change_fields(change, "pf-x-1") == (9, "add")


def test_the_change_kind_is_decided_by_script():
    agent = {"seed": False}
    assert collect.change_kind(None, CODE, None) == "first rule"
    assert collect.change_kind({"seed": True}, CODE, BASE_CODE) == "first punishment"
    zero = "punishment = th.zeros_like(c[..., -1])  # never\n"
    assert collect.change_kind(agent, CODE, zero) == "first punishment"
    reformatted = "punishment = slope*th.relu(target - c[...,-1])  # same\n"
    assert collect.change_kind(agent, reformatted, BASE_CODE) == "values only"
    assert collect.change_kind(agent, CODE, BASE_CODE) == "rated"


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
    item = rate.items_of(VERSION)[0]
    client = FakeClient(['{"features": ["x", "none of these"]}', '{"features": ["y"]}'])
    record = rate.rate(client, item, "rules", "sha", DIMS)
    assert record["valid"] and record["attempts"] == 2
    assert record["labels"] == {"features": ["y"]} and record["kind"] == "rule"
    assert "only on its own" in client.seen[1][-1]["content"]
    assert record["usage"]["prompt_tokens"] == 20
    client = FakeClient(["nonsense"] * 3)
    record = rate.rate(client, item, "rules", "sha", DIMS)
    assert not record["valid"] and record["attempts"] == 3 and record["labels"] is None


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_collect_reads_the_run_folder_and_skips_the_seed(tmp_path):
    chain = "pfsoc-exp2-m-1"
    camp = {
        "generations": [
            {"index": g, "members": [{"name": chain, "version": g}]}
            for g in (1, 2, 3, 4, 5)
        ]
    }
    write(tmp_path / "campaign/dais-one-change-exp2.json", json.dumps(camp))
    write(tmp_path / "campaign/dais-one-change-exp2.rows.json", "[]")
    wt = tmp_path / "worktrees"
    write(wt / f"{chain}.state.json", json.dumps({"status": "scored", "data": {}}))
    run = {"models": ["local/org/Model-X"], "accepted": True}
    score = {"pool": 64.2, "pool_se": 1.5}
    state = {"status": "scored", "data": {"agent_runs": [run], "score": score}}
    rules = wt / chain / "configs/managers/rule_based"
    write(
        rules / f"{chain}.yml", "params: {}\ncode: |\n  punishment = th.zeros_like(c)\n"
    )
    for v, base, refs in (
        (2, chain, ""),
        (3, f"{chain}-v2", "## References\n\n- none\n"),
    ):
        write(wt / f"{chain}-v{v}.state.json", json.dumps(state))
        notes = (
            f"# x\n\n## Explorations\n\n1. a\n\n## Change\n\n- Base version: {base}\n"
            "- Operation: add\n\n## Rule\n\nR\n\n## Rationale\n\nWhy.\n\n" + refs
        )
        write(wt / f"{chain}/notes/policy_finder/{chain}-v{v}.md", notes)
        rule = {
            "params": {"k": {"definition": "a factor", "type": "float"}},
            "sweep_config": {"k": [0, v]},
            "code": "punishment = k * c\n",
        }
        write(rules / f"{chain}-v{v}.yml", yaml.safe_dump(rule))
    # v4 only in its version folder (run_store.py), v5 failed: skipped
    v4 = tmp_path / f"chains/{chain}/versions/{chain}-v4"
    write(v4 / "state.json", json.dumps(state))
    write(v4 / f"notes/{chain}-v4.md", f"## Change\n\n- Base version: {chain}-v3\n")
    write(v4 / f"rule/{chain}-v4.yml", "params: {}\ncode: |\n  punishment = c\n")
    failed = {"status": "failed", "data": {"agent_runs": [run]}}
    write(wt / f"{chain}-v5.state.json", json.dumps(failed))
    first, second, third = collect.collect(tmp_path)
    assert third["change_kind"] == "rated" and third["base_id"] == second["id"]
    assert third["run"] == tmp_path.name
    assert first["id"] == f"dais-one-change-exp2/{chain}-v2"
    assert (first["mode"], first["setting"], first["version"]) == (
        "one-change",
        "exp2",
        2,
    )
    assert (first["base_version"], first["operation"]) == (1, "add")
    assert first["change_kind"] == "first punishment"
    assert first["origin_model"] == "org/Model-X"
    assert first["sections"]["Rationale"] == "Why."
    assert first["params"]["k"]["range"] == [0, 2]
    assert (first["score"], first["code"]) == (64.2, "punishment = k * c\n")
    assert first["references"] is None  # no References section: absent
    assert second["base_id"] == first["id"] and second["references"] == []
    assert second["change_kind"] == "values only"  # only the range differs


def test_majority_and_kappas():
    cats = ["x", "y", "z"]
    assert aggregate.majority_set([["x", "y"], ["x"], ["y", "z"]], cats) == ["x", "y"]
    assert aggregate.majority_set([["x"], None, None], cats) is None
    assert aggregate.cohen_kappa(list("aabb"), list("abbb")) == pytest.approx(0.5)
    rows = [list("aaa"), list("aab"), list("bbb"), list("abb")]
    assert aggregate.fleiss_kappa(rows) == pytest.approx(1 / 3)
    assert aggregate.fleiss_kappa([list("aaa"), list("bbb")]) == pytest.approx(1)


def test_aggregate_writes_majorities_agreement_and_consistency(tmp_path):
    book = tmp_path / "rulebook.md"
    book.write_text(
        "## Label: features\n\nChoose all that apply.\n\n"
        "- **x**: X.\n- **y**: Y.\n- **none of these**: N.\n"
    )
    _, sha, _ = rate.load_rulebook(book)
    given = {  # item: the three raters' features
        "v1#rule": (["x"], ["x"], ["y"]),
        "v2#rule": (["x", "y"], ["x", "y"], None),
        "v2#change": (["y"], ["y"], ["x"]),
        "v3#rule": (["x"], ["x"], ["x"]),
    }
    paths = []
    for i, rater in enumerate(("r1", "r2", "r3")):
        lines = [
            {
                "id": item,
                "model": rater,
                "rulebook_sha": sha,
                "valid": answers[i] is not None,
                "labels": answers[i] and {"features": answers[i]},
            }
            for item, answers in given.items()
        ]
        lines.append({**lines[0], "rulebook_sha": "old", "labels": None})
        paths.append(tmp_path / f"{rater}.jsonl")
        paths[-1].write_text("".join(json.dumps(x) + "\n" for x in lines))
    versions = [
        {"id": "v1", "change_kind": "first rule"},
        {"id": "v2", "change_kind": "rated", "base_id": "v1"},
        {"id": "v3", "change_kind": "first punishment", "base_id": "v0"},
    ]
    rows, results, _ = aggregate.aggregate(versions, paths, book)
    assert rows[0]["rule [majority]"] == "x" and rows[0]["change [majority]"] is None
    assert rows[1]["rule [majority]"] == "x;y" and rows[1]["change [majority]"] == "y"
    assert rows[1]["consistent"] is True  # y added, and the change names y
    assert rows[2]["change [majority]"] == "x"  # its rule features
    assert rows[1]["rule [r3]"] is None and rows[1]["change [r3]"] == "x"
    pair = results["rule"]["x"]["pairs"][0]
    assert pair["raters"] == ["r1", "r2"] and pair["n"] == 3
    assert results["change"]["y"]["fleiss"]["n"] == 1
    assert results["consistency"] == {
        "n": 1,
        "consistent": 1,
        "rate": 1.0,
        "no_difference": 0,
    }
    assert results["overall"]["rule"]["exact_all"] == {"n": 2, "rate": 0.5}
    assert "Fleiss" in aggregate.report_md(results, sha)


def test_the_sample_is_stratified_by_item_kind_and_fixed_by_its_seed():
    rows = [
        {
            "id": f"v{i}",
            "origin_model": m,
            "mode": "one-change",
            "change_kind": kind,
            "rule [majority]": "x",
            "change [majority]": "y" if kind == "rated" else "",
        }
        for i, (m, kind) in enumerate([("A", "rated")] * 5 + [("B", "first rule")] * 3)
    ]
    drawn = sample.draw(rows, 2, seed=1)
    assert set(drawn) == {
        ("rule", "A", "one-change", "x"),
        ("change", "A", "one-change", "y"),
        ("rule", "B", "one-change", "x"),
    }
    assert all(len(v) == 2 for v in drawn.values())
    assert drawn == sample.draw(list(reversed(rows)), 2, seed=1)


def test_references_are_read_from_the_notes():
    refs = "1. Fehr and Gächter, 2000, Cooperation and punishment\n- Ostrom, 1990, X\n"
    assert collect.note_references({"References": refs}) == [
        "Fehr and Gächter, 2000, Cooperation and punishment",
        "Ostrom, 1990, X",
    ]
    wrapped = "- Ostrom, 1990, Governing: for\n  Collective Action.\n- X, 2000, Y\n"
    assert collect.note_references({"References": wrapped}) == [
        "Ostrom, 1990, Governing: for Collective Action.",
        "X, 2000, Y",
    ]
    assert collect.note_references({"References": "none"}) == []
    assert collect.note_references({"References": "- none for the grid\n"}) == []
    old = {"Rationale": "Why.\n\nReference: Ostrom, 1990, X\n"}
    assert collect.note_references(old) == ["Ostrom, 1990, X"]
    assert collect.note_references({"Rationale": "No references."}) is None
    cited = references.version_citations(
        [{"id": "a", "references": None}, {"id": "b", "references": []}]
    )
    assert cited == [("a", "absent", []), ("b", "none", [])]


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
    article = {**a, "title": "Why free ride?", "authors": ["J Andreoni"], "year": 1988}
    paper = {
        **article,
        "title": "Why Free Ride? Strategies",
        "authors": ["J Andereoni"],
    }
    assert references.same_work(article, paper)
    assert not references.same_work(article, {**paper, "year": 1989})
    assert all("mailto" not in u for u in calls)
    n = len(calls)
    assert references.resolve(citations, cache) == found and len(calls) == n


def test_the_citation_table_counts_versions_per_experiment():
    versions = [
        {"id": f"v{i}", "setting": "exp2", "mode": "one-change"} for i in range(4)
    ]
    cited = [("v0", "note", ["A"]), ("v1", "note", ["A", "B"])]
    cited += [("v2", "none", []), ("v3", "absent", [])]
    record = {"found": False}
    works = {
        "a": {
            "work": "a",
            "record": record,
            "variants": ["A"],
            "cited_by": ["v0", "v1"],
        },
        "b": {"work": "b", "record": record, "variants": ["B"], "cited_by": ["v1"]},
    }
    groups, rows = references.citation_table(versions, cited, works)
    assert groups[("exp2", "one-change")] == {"versions": 4, "any": 2, "absent": 1}
    assert [(r["label"], r["versions"], r["share"]) for r in rows] == [
        ("A", 2, 0.5),
        ("B", 1, 0.25),
    ]
