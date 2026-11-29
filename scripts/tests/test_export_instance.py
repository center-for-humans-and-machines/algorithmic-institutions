"""Tests for scripts/policy_finder/export_instance.py: what an agent sees."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "policy_finder/export_instance.py"
SPEC = importlib.util.spec_from_file_location("export_instance", SCRIPT)
ex = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ex)

NAME = "pf-20990101-1"
OTHER = "pf-20990101-12"


def _write(root, rel, text="x\n"):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def layout(tmp_path):
    """A worktree at version 2 with foreign files, a main checkout with data."""
    wt, main, exports = tmp_path / "wt", tmp_path / "main", tmp_path / "exports"
    exports.mkdir()
    _write(wt, ".git", "gitdir: /somewhere\n")
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2"}))
    _write(wt, ".claude/agents/policy-finder.md", "agent\n")
    _write(wt, ".claude/agents/policy-finder-host.md", "host\n")
    _write(wt, ".claude/skills/policy-finder/SKILL.md", "skill\n")
    _write(wt, ".claude/settings.json", "{}\n")
    _write(wt, "src/aimanager/x.py", "y = 1\n")
    _write(wt, "configs/managers/rule_based/.gitkeep", "")
    _write(wt, f"configs/managers/rule_based/{NAME}.yml", "v1 rule\n")
    _write(wt, "configs/managers/rule_based/pf-20261008-3-v6.yml", "cem\n")
    _write(wt, f"configs/managers/rule_based/{OTHER}.yml", "other\n")
    _write(wt, "configs/managers/rule_based/params/pf-20261008-3-v6_best.json", "{}\n")
    _write(wt, f"configs/simulation/policy_finder/{NAME}_sweep_p1of2.yml", "sweep\n")
    _write(wt, "configs/simulation/manager_testing/26_LEVIN_ah_vs_pf_top_batched.yml", "x\n")
    _write(wt, "configs/simulation/manager_testing/25_LEVIN_run1.yml", "ref\n")
    _write(wt, f"notes/policy_finder/{NAME}.md", "v1 notes\n")
    _write(wt, f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json", "{}\n")
    _write(wt, f"plots/simulation/policy_finder/{OTHER}_sweep/sweep.json", "{}\n")
    _write(wt, f"scripts/policy_finder/{NAME}/explore.py", "a = 1\n")
    _write(wt, "scripts/policy_finder/pipeline.py", "code\n")
    _write(wt, "scripts/policy_finder/observation_app/dashboard.py", "dash\n")
    _write(main, "experiments/2group_8agent_50ep.csv", "human,data\n")
    _write(main, "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/per_round.parquet",
           "PAR1")
    return wt, main, exports


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_build_keeps_only_the_lineage(layout):
    wt, main, exports = layout
    export = Path(ex.build(wt, main, exports))
    assert export == exports / f"{NAME}-v2"
    assert _files(export) == sorted([
        ".claude/agents/policy-finder-host.md",
        ".claude/agents/policy-finder.md",
        ".claude/policy_finder.json",
        "configs/managers/rule_based/.gitkeep",
        f"configs/managers/rule_based/{NAME}.yml",
        f"configs/simulation/policy_finder/{NAME}_sweep_p1of2.yml",
        "configs/simulation/manager_testing/25_LEVIN_run1.yml",
        "experiments/2group_8agent_50ep.csv",
        f"notes/policy_finder/{NAME}.md",
        f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json",
        "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/per_round.parquet",
        f"scripts/policy_finder/{NAME}/explore.py",
        "src/aimanager/x.py",
    ])
    # the write folders exist for the read-write mounts, the manifest outside
    assert (export / "configs/managers/rule_based/params").is_dir()
    manifest = json.loads((exports / f"{NAME}-v2{ex.MANIFEST}").read_text())
    assert f"configs/managers/rule_based/{NAME}.yml" in manifest["files"]


def test_lineage_names():
    assert ex._lineage(NAME, NAME)
    assert ex._lineage(f"{NAME}-v3.yml", NAME)
    assert ex._lineage(f"{NAME}_sweep_p1of2.yml", NAME)
    assert not ex._lineage(OTHER, NAME)
    assert not ex._lineage(f"{OTHER}-v2.yml", NAME)
    assert not ex._lineage("pf-20261008-3-v6.yml", NAME)


def test_build_fails_on_a_leak(layout):
    wt, main, exports = layout
    _write(wt, "src/aimanager/notes.py", f"# compare with {OTHER}\n")
    with pytest.raises(ex.ExportError, match=OTHER):
        ex.build(wt, main, exports)


def test_sibling_pattern_follows_the_prefix():
    pattern = ex.sibling_pattern("pfq-exp2-20261127-3")
    found = {m.group(0) for m in pattern.finditer(
        "pfq-exp2-20261127-5 and pfq-exp2-20261127-3-v2, pf-20261104-12,"
        " xpfq-exp2-20261127-7, pfq-exp1-20261127-2")}
    assert found == {"pfq-exp2-20261127-5", "pfq-exp2-20261127-3", "pf-20261104-12"}


def test_build_needs_the_data(layout):
    wt, main, exports = layout
    (main / "experiments/2group_8agent_50ep.csv").unlink()
    with pytest.raises(ex.ExportError, match="2group_8agent_50ep"):
        ex.build(wt, main, exports)


def test_collect(layout):
    wt, main, exports = layout
    export = Path(ex.build(wt, main, exports))
    _write(export, f"configs/managers/rule_based/{NAME}-v2.yml", "v2 rule\n")
    _write(export, f"notes/policy_finder/{NAME}-v2.md", "v2 notes\n")
    _write(export, f"scripts/policy_finder/{NAME}/new.py", "b = 2\n")
    assert ex.collect(wt, exports) == []
    assert (wt / f"configs/managers/rule_based/{NAME}-v2.yml").read_text() == "v2 rule\n"
    assert (wt / f"scripts/policy_finder/{NAME}/new.py").exists()
    assert (wt / f"scripts/policy_finder/{NAME}/explore.py").exists()


def test_collect_reports_strays(layout):
    wt, main, exports = layout
    export = Path(ex.build(wt, main, exports))
    _write(export, f"configs/managers/rule_based/{NAME}.yml", "v1 changed\n")
    _write(export, "configs/managers/rule_based/extra.yml", "new\n")
    (export / f"notes/policy_finder/{NAME}.md").unlink()
    assert ex.collect(wt, exports) == sorted([
        f"configs/managers/rule_based/{NAME}.yml",
        "configs/managers/rule_based/extra.yml",
        f"notes/policy_finder/{NAME}.md",
    ])
    # an earlier version's file is never copied back
    assert (wt / f"configs/managers/rule_based/{NAME}.yml").read_text() == "v1 rule\n"


def test_an_exp1_export_holds_its_own_game(layout):
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "setting": "exp1"}))
    _write(wt, ".claude/agents/policy-finder-exp1.md",
           "---\nname: policy-finder-exp1\nmodel: opus\n---\n\nThe exp1 game.\n")
    _write(wt, "docs/reports/basics.md", "exp2 game\n")
    _write(wt, "docs/reports/basics_exp1.md", "exp1 game\n")
    _write(wt, "configs/simulation/manager_testing/28_EXP1_baselines.yml", "rl\n")
    _write(main, "experiments/pilot_random1_player_round_slim.csv", "pilot\n")
    _write(main, "plots/simulation/29_EXP1_reference/per_round.parquet", "PAR1")
    export = Path(ex.build(wt, main, exports))
    files = _files(export)
    # the exp1 definition, under the name policy-finder-host starts
    agent = (export / ".claude/agents/policy-finder.md").read_text()
    assert agent.startswith("---\nname: policy-finder\n") and "The exp1 game." in agent
    assert ".claude/agents/policy-finder-exp1.md" not in files
    assert "experiments/pilot_random1_player_round_slim.csv" in files
    assert "plots/simulation/29_EXP1_reference/per_round.parquet" in files
    assert "docs/reports/basics_exp1.md" in files
    for gone in ("docs/reports/basics.md", "experiments/2group_8agent_50ep.csv",
                 "configs/simulation/manager_testing/28_EXP1_baselines.yml"):
        assert gone not in files


def test_an_exp2_export_has_no_exp1_game(layout):
    wt, main, exports = layout
    _write(wt, "docs/reports/basics_exp1.md", "exp1 game\n")
    _write(wt, "configs/simulation/manager_testing/27_LEVIN_pf_proxy_vs_cem_batched.yml",
           f"rule: {OTHER}\n")
    files = _files(Path(ex.build(wt, main, exports)))
    assert "docs/reports/basics_exp1.md" not in files
    assert (Path(exports) / f"{NAME}-v2/.claude/agents/policy-finder.md").read_text() == "agent\n"


def _multi(layout):
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "setting": "exp2_multi"}))
    _write(wt, ".claude/agents/policy-finder-exp2-multi.md",
           "---\nname: policy-finder-exp2-multi\nmodel: opus\n---\n\nAny manager.\n")
    _write(wt, "docs/reports/basics.md", "exp2 game, against ah\n")
    _write(wt, "docs/reports/basics_exp2_multi.md", "the game, another manager\n")
    _write(wt, "configs/simulation/opponents/exp2_multi.yml", "opponent_1: {name: x}\n")
    _write(wt, "configs/simulation/manager_testing/25_LEVIN_run1_ah_zero_pairings_batched.yml",
           "template\n")
    _write(wt, "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/x.jpg", "jpg")
    _write(wt, f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json",
           '{"opponents": ["opponent_1"]}\n')
    return wt, main, exports


def test_an_exp2_multi_export_tells_nothing_of_the_opponents(layout):
    wt, main, exports = _multi(layout)
    export = Path(ex.build(wt, main, exports))
    files = _files(export)
    agent = (export / ".claude/agents/policy-finder.md").read_text()
    assert agent.startswith("---\nname: policy-finder\n") and "Any manager." in agent
    assert "docs/reports/basics_exp2_multi.md" in files
    assert "experiments/2group_8agent_50ep.csv" in files
    # its own results, under opaque keys, stay
    assert f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json" in files
    for gone in ("docs/reports/basics.md",
                 "configs/simulation/opponents/exp2_multi.yml",
                 f"configs/simulation/policy_finder/{NAME}_sweep_p1of2.yml",
                 "configs/simulation/manager_testing/25_LEVIN_run1_ah_zero_pairings_batched.yml"):
        assert gone not in files
    assert not any(f.startswith("plots/simulation/25_LEVIN") for f in files)


@pytest.mark.parametrize("text", ["Levin's rule", "x_s001_vs_ah", "punishment_multinomial_x"])
def test_an_exp2_multi_export_fails_on_an_opponent_term(layout, text):
    wt, main, exports = _multi(layout)
    _write(wt, "src/aimanager/hint.py", f"# {text}\n")
    with pytest.raises(ex.ExportError, match="its opponents"):
        ex.build(wt, main, exports)


def test_other_exports_hold_no_opponents_file(layout):
    wt, main, exports = layout
    _write(wt, "configs/simulation/opponents/exp2_multi.yml", "rule: pf-20261104-12-v7\n")
    _write(wt, "docs/reports/basics_exp2_multi.md", "multi game\n")
    files = _files(Path(ex.build(wt, main, exports)))
    assert "configs/simulation/opponents/exp2_multi.yml" not in files
    assert "docs/reports/basics_exp2_multi.md" not in files


def test_an_exp2_diff_export_has_its_own_game_doc_and_the_ah_reference(layout):
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "setting": "exp2_diff"}))
    _write(wt, ".claude/agents/policy-finder-exp2-diff.md",
           "---\nname: policy-finder-exp2-diff\nmodel: opus\n---\n\nLead over ah.\n")
    _write(wt, "docs/reports/basics.md", "exp2 game\n")
    _write(wt, "docs/reports/basics_exp2_multi.md", "multi game\n")
    _write(wt, "docs/reports/basics_exp2_diff.md", "the lead over ah\n")
    _write(wt, "configs/simulation/opponents/exp2_diff.yml", "ah: {name: ah}\n")
    _write(wt, "plots/simulation/29_EXP1_reference/x.jpg", "jpg")
    export = Path(ex.build(wt, main, exports))
    files = _files(export)
    agent = (export / ".claude/agents/policy-finder.md").read_text()
    assert agent.startswith("---\nname: policy-finder\n") and "Lead over ah." in agent
    assert "docs/reports/basics_exp2_diff.md" in files
    for gone in ("docs/reports/basics.md", "docs/reports/basics_exp2_multi.md",
                 "configs/simulation/opponents/exp2_diff.yml",
                 "plots/simulation/29_EXP1_reference/x.jpg"):
        assert gone not in files
    assert any(f.startswith("plots/simulation/25_LEVIN") for f in files)


def test_other_exports_hold_no_diff_game_doc(layout):
    wt, main, exports = layout
    _write(wt, "docs/reports/basics_exp2_diff.md", "the lead over ah\n")
    assert "docs/reports/basics_exp2_diff.md" not in _files(Path(ex.build(wt, main, exports)))


OPEN_WEIGHT = {"harness": "opencode", "model": "qwen/qwen3-coder-next",
               "min_params": 0, "max_params": 5, "sobol_points": 256,
               "python": "python3", "start_commit": "abc", "base_url": "http://n:1/v1"}


@pytest.mark.parametrize("setting", ["exp2", "exp1"])
@pytest.mark.parametrize("mode, version, prompt", [
    ("free", 1, "zero_shot"), ("single_idea", 2, "one_change")])
def test_an_open_weight_export(layout, setting, mode, version, prompt):
    """The open-weight path: the built prompt of its mode and setting, the
    agent folder policy_finder/ with the instance file and the reference, no
    .claude/."""
    wt, main, exports = layout
    stem = NAME if version == 1 else f"{NAME}-v{version}"
    conf = {**OPEN_WEIGHT, "name": NAME, "version": version, "rule_name": stem,
            "setting": setting, "mode": mode, "base_version": NAME}
    _write(wt, ".claude/policy_finder.json", json.dumps(conf))
    _write(wt, "src/aimanager/AGENTS.md", "repo rules\n")
    _write(main, "experiments/pilot_random1_player_round_slim.csv", "a\n1\n")
    _write(main, "plots/simulation/29_EXP1_reference/aggregates.csv", "a\n1\n")
    export = Path(ex.build(wt, main, exports))
    files = _files(export)
    built = Path(ex.PROMPTS)
    assert (export / ".opencode/agents/policy-finder.md").read_text() == (
        built / f"{prompt}-{setting}.md").read_text()
    assert (export / "policy_finder/policy_finder_reference.md").read_text() == (
        built / f"reference-{prompt}-{setting}.md").read_text()
    seen = json.loads((export / "policy_finder/policy_finder.json").read_text())
    assert set(seen) <= set(ex.AGENT_KEYS) and seen["setting"] == setting
    assert "base_url" not in seen and "harness" not in seen
    assert not any(f.startswith(".claude/") for f in files)
    assert "src/aimanager/AGENTS.md" not in files
    assert ".opencode/plugins/tool-budget.js" in files
    assert (export / ".opencode/.gitignore").read_text() == ex.OPENCODE_GITIGNORE


def test_an_opencode_config_needs_a_model_server():
    with pytest.raises(ex.ExportError, match="base_url"):
        ex.opencode_config({"model": "qwen3-coder-next"})


def test_opencode_config_for_a_local_server():
    config = ex.opencode_config({"model": "qwen3-coder-next",
                                 "base_url": "http://node:8000/v1"})
    assert config["model"] == "local/qwen3-coder-next"
    local = config["provider"]["local"]
    assert local["options"] == {"baseURL": "http://node:8000/v1",
                                "apiKey": "{env:PF_LLM_API_KEY}"}


def _note(stem, explorations="E.\n", rule="R.\n"):
    return (f"# {stem}\n\n## Explorations\n\n{explorations}\n## Findings\n\nF.\n\n"
            f"## Change\n\n- Base version: x\n\n## Rule\n\n{rule}\n## Rationale\n\nWhy.\n")


def test_a_one_change_export_cuts_the_earlier_notes(layout):
    """Each section at its cap, cut at a line break and marked; the Rule only
    from the base version; the worktree keeps the notes whole."""
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps({
        **OPEN_WEIGHT, "name": NAME, "version": 3, "rule_name": f"{NAME}-v3",
        "setting": "exp2", "mode": "single_idea", "base_version": f"{NAME}-v2"}))
    long = "".join(f"{i:04d} " + "x" * 94 + "\n" for i in range(100))  # 10,000 chars
    for stem in (NAME, f"{NAME}-v2"):
        _write(wt, f"notes/policy_finder/{stem}.md", _note(stem, long, f"rule of {stem}\n"))
    export = Path(ex.build(wt, main, exports))
    v1 = (export / f"notes/policy_finder/{NAME}.md").read_text()
    v2 = (export / f"notes/policy_finder/{NAME}-v2.md").read_text()
    assert ex.RULE_MARK in v1 and f"rule of {NAME}\n" not in v1
    assert f"rule of {NAME}-v2" in v2 and ex.RULE_MARK not in v2
    explorations = v2.split("## Explorations\n\n")[1].split("\n## Findings")[0]
    kept, mark = explorations.rstrip("\n").rsplit("\n", 1)
    assert len(kept) <= 6000 and kept.endswith("x")  # whole lines only
    assert mark == ex.CUT_MARK.format(cut=len(long.strip()) - len(kept),
                                      total=len(long.strip()))
    assert "## Findings\n\nF.\n" in v2 and v2.endswith("## Rationale\n\nWhy.\n")
    assert long in (wt / f"notes/policy_finder/{NAME}-v2.md").read_text()


def test_a_short_note_is_passed_on_unchanged():
    note = _note("pf-x-v2")
    assert ex.cut_note(note, True) == note


@pytest.mark.parametrize("trick", [
    "## Appendix\n\n",                      # a heading of its own
    "```markdown\n## Findings\n```\n\n",  # a template heading in a fence
    "## Explorations\n\n",                  # the heading again
])
def test_a_cap_cannot_be_bypassed(trick):
    """Whatever follows a template heading up to the next one is capped with
    it; text before the first one is not passed on."""
    long = "".join("y" * 99 + "\n" for _ in range(100))
    note = _note("pf-x-v2", "E.\n" + trick + long)
    short = ex.cut_note(note, True)
    assert len(short) < 6000 + 2500 + 1500 + 2000 + 2000 + 1000
    assert ex.CUT_MARK.split("{")[0] in short
    assert ex.cut_note("# t\nsecret " + "z" * 9000 + "\n" + note.split("\n", 1)[1],
                       True).count("z") == 0


def _points(text):
    """A compact file's points back as {point: {field: value}}."""
    data = json.loads(text)
    cols = data["columns"]
    return data, {row[0]: dict(zip(cols[1:], row[1:])) for row in data["points"]}


def _sweep(n=256, base=50.0):
    points = [{"name": f"{NAME}_s{i:03d}",
               "params": {f"a_long_parameter_name_{j}": 1 / (i + j + 3) for j in range(5)},
               "pool": base + i / 7, "pool_se": 2.123456, "members": 3.98765,
               "n_episodes": 500} for i in range(n)]
    return {"best": {"a_long_parameter_name_0": 0.123456789}, "best_name": f"{NAME}_s255",
            "n_episodes": 500, "points": points}


@pytest.mark.parametrize("open_weight", [True, False])
def test_sweep_files_are_tables_on_the_open_weight_path_only(layout, open_weight):
    """The open-weight export holds compact sweep results (fewer tool calls to
    read): a table, the same points and values at four digits, best first;
    the handover export the files as the pipeline wrote them."""
    wt, main, exports = layout
    if open_weight:
        _write(wt, ".claude/policy_finder.json", json.dumps({
            **OPEN_WEIGHT, "name": NAME, "version": 2, "rule_name": f"{NAME}-v2",
            "setting": "exp2", "mode": "single_idea", "base_version": NAME}))
    sweep = _sweep()
    rel = f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json"
    _write(wt, rel, json.dumps(sweep, indent=2))
    export = Path(ex.build(wt, main, exports))
    text = (export / rel).read_text()
    if not open_weight:
        assert text == json.dumps(sweep, indent=2)
        return
    data, points = _points(text)
    assert data["columns"] == ["point", *sweep["points"][0]["params"], "pool", "pool_se",
                               "members"]  # n_episodes once, in the head
    assert data["n_episodes"] == 500 and data["best"] == {"a_long_parameter_name_0": 0.1235}
    assert points == {
        p["name"].rsplit("_", 1)[1]: {**ex._round(p["params"]), "pool": ex._round(p["pool"]),
                                      "pool_se": 2.123, "members": 3.988}
        for p in sweep["points"]}
    assert data["points"][0][0] == "s255"  # best first
    assert text.count("\n") == 259 and len(text.encode()) < 51_200  # one row a line
    # the worktree keeps full precision for the pipeline
    assert json.loads((wt / rel).read_text()) == sweep


def test_a_field_that_differs_stays_a_column():
    sweep = _sweep(4)
    sweep["points"][1]["n_episodes"] = 499
    data, points = _points(ex.slim_json(sweep, "points", "pool"))
    assert data["columns"][-1] == "n_episodes" and points["s001"]["n_episodes"] == 499


def test_points_without_a_common_layout_stay_objects():
    sweep = _sweep(4)
    sweep["points"][2]["params"] = {"other": 1.0}
    data = json.loads(ex.slim_json(sweep, "points", "pool"))
    assert "columns" not in data and data["points"][0]["name"] == f"{NAME}_s003"


def test_a_long_slim_file_is_said_loudly(tmp_path, capsys):
    sweep = tmp_path / f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json"
    sweep.parent.mkdir(parents=True)
    big = _sweep()
    for p in big["points"]:
        p["params"] = {f"p{j}": 1 / 3 for j in range(200)}
    sweep.write_text(json.dumps(big))
    ex.slim_sweep_files(tmp_path)
    assert "read limit" in capsys.readouterr().err


def test_landscapes_points_become_a_table_and_no_line_is_cut():
    # a landscapes.json: profiles of 101 points per parameter
    profiles = {f"param_{j}": {"x": [k / 100 for k in range(101)],
                               "mean": [60 + k / 7 for k in range(101)],
                               "sd": [1.2345 + k / 1000 for k in range(101)]}
                for j in range(5)}
    data = {"rule": "r", "profiles": profiles,
            "points": [{"name": f"s{i:03d}", "mean": 60 + i / 3, "sd": 1.1} for i in range(256)]}
    text = ex.slim_json(data, "points", "mean")
    slim, points = _points(text)
    assert slim["profiles"]["param_3"]["mean"][100] == round(60 + 100 / 7, 2)
    assert slim["columns"] == ["point", "mean", "sd"] and points["s255"]["mean"] == 145.0
    assert max(len(line) for line in text.splitlines()) <= ex.LINE_CHARS


def test_no_single_idea_agent_on_the_handover_path(layout):
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "setting": "exp2_multi",
         "mode": "single_idea"}))
    with pytest.raises(ex.ExportError, match="no agent for mode single_idea on the handover"):
        ex.build(wt, main, exports)


def test_references_are_passed_on_from_every_version_at_their_cap():
    note = ("# x\n\n## Explorations\n\nE.\n\n## Findings\n\nF.\n\n## Rule\n\nR.\n\n"
            "## Rationale\n\nWhy.\n\n## References\n\n" + "A, 2020, T.\n" * 200)
    for base in (True, False):
        out = ex.cut_note(note, base)
        refs = out.split("## References\n\n", 1)[1]
        assert refs.startswith("A, 2020, T.") and "[cut:" in refs
        assert len(refs) < 1000 + 200
