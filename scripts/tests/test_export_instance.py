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


def test_a_single_idea_export_has_its_agent(layout):
    """Mode single_idea on the handover path: its own agent definition."""
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "mode": "single_idea",
         "base_version": NAME}))
    _write(wt, ".claude/agents/policy-finder-single-idea.md",
           "---\nname: policy-finder-single-idea\nmodel: claude-opus-5-5\n---\none idea\n")
    export = Path(ex.build(wt, main, exports))
    agent = (export / ".claude/agents/policy-finder.md").read_text()
    assert "name: policy-finder\n" in agent and "one idea" in agent
    assert not (export / ".claude/agents/policy-finder-single-idea.md").exists()


AGENT = Path(__file__).resolve().parents[2] / ".claude/agents/policy-finder-single-idea.md"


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


def test_an_openrouter_config():
    config = ex.opencode_config({"model": "qwen/qwen3-coder-next",
                                 "providers": ["parasail/bf16"]})
    assert config["model"] == "openrouter/qwen/qwen3-coder-next"
    router = config["provider"]["openrouter"]
    assert router["options"] == {"apiKey": "{env:OPENROUTER_API_KEY}"}
    assert router["models"]["qwen/qwen3-coder-next"]["options"]["provider"] == {
        "order": ["parasail/bf16"], "allow_fallbacks": False}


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


@pytest.mark.parametrize("open_weight", [True, False])
def test_sweep_files_are_slim_on_the_open_weight_path_only(layout, open_weight):
    """The open-weight export holds compact sweep results (fewer tool calls to
    read); the handover export the files as the pipeline wrote them."""
    wt, main, exports = layout
    if open_weight:
        _write(wt, ".claude/policy_finder.json", json.dumps({
            **OPEN_WEIGHT, "name": NAME, "version": 2, "rule_name": f"{NAME}-v2",
            "setting": "exp2", "mode": "single_idea", "base_version": NAME}))
    points = [{"name": f"{NAME}_s{i:03d}", "params": {"k": 1 / (i + 3), "m": i},
               "pool": 50 + i / 7, "pool_se": 2.123456, "members": 3.98765,
               "n_episodes": 500} for i in range(256)]
    sweep = {"best": {"k": 0.123456789}, "best_name": f"{NAME}_s255", "points": points}
    _write(wt, f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json",
           json.dumps(sweep, indent=2))
    export = Path(ex.build(wt, main, exports))
    text = (export / f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json").read_text()
    if not open_weight:
        assert text == json.dumps(sweep, indent=2)
        return
    slim = json.loads(text)
    # the same keys and points, rounded, best first, one point per line
    assert set(slim) == set(sweep) and len(slim["points"]) == 256
    assert slim["points"][0]["name"] == f"{NAME}_s255"
    assert slim["points"][0]["pool_se"] == 2.123 and slim["best"] == {"k": 0.1235}
    assert text.count("\n") == 259 and len(text) < 50_000
    # the worktree keeps full precision for the pipeline
    full = json.loads((wt / f"plots/simulation/policy_finder/{NAME}_sweep/sweep.json")
                      .read_text())
    assert full["points"][0]["pool_se"] == 2.123456


def test_slim_files_keep_the_scores_resolution(tmp_path, capsys):
    # exp1-like pools of 630 to 660: 4 significant digits keep them apart
    points = [{"name": f"pf-x-v7_s{i:03d}",
               "params": {f"a_long_parameter_name_{j}": 1 / (i + j + 3) for j in range(5)},
               "pool": 630 + 30 * i / 256, "pool_se": 2.123456, "members": 3.98765,
               "n_episodes": 500} for i in range(256)]
    sweep = tmp_path / "plots/simulation/policy_finder/pf-x-v7_sweep/sweep.json"
    sweep.parent.mkdir(parents=True)
    sweep.write_text(json.dumps({"points": points}, indent=2))
    ex.slim_sweep_files(tmp_path)
    slim = json.loads(sweep.read_text())["points"]
    assert len({p["pool"] for p in slim}) == len({round(630 + 30 * i / 256, 1)
                                                  for i in range(256)})
    assert slim[0]["pool_se"] == 2.123
    # over the read limit even so: said loudly, still 4 digits, best first
    assert len(sweep.read_text().encode()) > ex.READ_LIMIT_BYTES
    assert "read limit" in capsys.readouterr().err
    assert slim[0]["name"] == "pf-x-v7_s255"


def test_slim_files_have_no_line_the_read_tool_cuts():
    # a landscapes.json: profiles of 101 points per parameter
    profiles = {f"param_{j}": {"x": [k / 100 for k in range(101)],
                               "mean": [60 + k / 7 for k in range(101)],
                               "sd": [1.2345 + k / 1000 for k in range(101)]}
                for j in range(5)}
    data = {"rule": "r", "profiles": profiles,
            "points": [{"name": f"s{i:03d}", "mean": 60 + i / 3, "sd": 1.1} for i in range(256)]}
    text = ex.slim_json(data, "points", "mean")
    assert json.loads(text)["profiles"]["param_3"]["mean"][100] == round(60 + 100 / 7, 2)
    assert max(len(line) for line in text.splitlines()) <= ex.LINE_CHARS


def test_an_exp1_single_idea_export(layout):
    """setting exp1, mode single_idea: the exp1 single-idea definition under
    the name policy-finder-host starts, exp1's view of the repo."""
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "setting": "exp1",
         "mode": "single_idea", "base_version": NAME}))
    _write(wt, ".claude/agents/policy-finder-exp1-single-idea.md",
           "---\nname: policy-finder-exp1-single-idea\nmodel: opus\n---\none idea, 4 players\n")
    _write(wt, ".claude/agents/policy-finder-single-idea.md",
           "---\nname: policy-finder-single-idea\nmodel: opus\n---\nexp2 game\n")
    _write(wt, "docs/reports/basics.md", "exp2 game\n")
    _write(wt, "docs/reports/basics_exp1.md", "exp1 game\n")
    _write(wt, "artifacts/manager/17_rl/model.pt", "rl")
    _write(main, "experiments/pilot_random1_player_round_slim.csv",
           "episode_id,round_number,contribution\n1,0,5\n1,1,6\n")
    _write(main, "plots/simulation/29_EXP1_reference/aggregates.csv", "a\n1\n")
    export = Path(ex.build(wt, main, exports))
    files = _files(export)
    agent = (export / ".claude/agents/policy-finder.md").read_text()
    assert "name: policy-finder\n" in agent and "one idea, 4 players" in agent
    for gone in ("docs/reports/basics.md", "artifacts/manager/17_rl/model.pt",
                 ".claude/agents/policy-finder-single-idea.md",
                 ".claude/agents/policy-finder-exp1-single-idea.md"):
        assert gone not in files
    assert "experiments/pilot_random1_player_round_slim.csv" in files


def test_no_agent_for_an_unknown_mode_and_setting(layout):
    wt, main, exports = layout
    _write(wt, ".claude/policy_finder.json", json.dumps(
        {"name": NAME, "version": 2, "rule_name": f"{NAME}-v2", "setting": "exp2_multi",
         "mode": "single_idea"}))
    with pytest.raises(ex.ExportError, match="no agent for mode single_idea"):
        ex.build(wt, main, exports)


EXP1_SI = AGENT.parent / "policy-finder-exp1-single-idea.md"


def _sections(text):
    out, name = {}, None
    for line in text.split("\n---\n", 1)[1].splitlines():
        if line.startswith("## "):
            name = line
        out.setdefault(name, []).append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def test_the_exp1_single_idea_definition_is_built_from_the_two():
    """Every section of the exp1 single-idea definition is one of Levin's two
    texts (policy-finder-exp1.md: the game; policy-finder-single-idea.md: the
    single-idea parts), apart from the edits listed in its pull request."""
    mine = _sections(EXP1_SI.read_text())
    exp1 = _sections((AGENT.parent / "policy-finder-exp1.md").read_text())
    single = _sections(AGENT.read_text())
    assert mine["## The game"] == exp1["## The game"]
    assert mine["## Your instance"] == single["## Your instance"].replace(
        "`python`\n(the interpreter to use) and `base_version` (the earlier version your rule"
        "\nstarts from, see One change).",
        "`python`\n(the interpreter to use), `setting` (here `exp1`) and `base_version` (the"
        "\nearlier version your rule starts from, see One change).")
    assert mine["## Your notes"] == single["## Your notes"]
    assert mine["## How to work"] == single["## How to work"].replace(
        "--sobol-points <sobol_points>` (a null\n   `max_params` is passed as `none`)",
        "--sobol-points <sobol_points> --setting exp1`\n"
        "   (a null `max_params` is passed as `none`)")
    assert mine["## One change"] == single["## One change"].replace(
        "dependence on the round, on the switch decisions, on a player's history, on\n"
        "the group or on the other manager.",
        "dependence on the round, on a player's history or on the group.")
    assert mine["## What to read"] == exp1["## What to read"].replace(
        "- From version 2 on, your instance's earlier versions (below).",
        "- Your instance's earlier versions (below).")
    text = EXP1_SI.read_text()
    for exp2_only in ("switch decisions", "switch groups", "`ah`", "other manager", "two groups", "in_group",
                      "2group_8agent_50ep", "25_LEVIN", "basics.md` has"):
        assert exp2_only not in text, exp2_only
    # nothing of the earlier campaigns or the RL manager
    assert not re.search(r"pf-\d{8}|\bRL\b|reinforcement|deployed", text)
