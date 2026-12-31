import json
import shutil

import pytest

from shared import dag, run

STEPS = [
    "versions",
    "chains",
    "references",
    "slices",
    "proprietary",
    "rules",
    "labels",  # from here on the labelling's outputs
    "agreement",
    "citations",
    "changes",
]


def test_everything_builds_from_fake_data_with_provenance(fake_data):
    for step in STEPS:
        run.run(f"search/preprocess/{step}")
    run.run_all()
    nodes = dag.load()
    targets = [n for n in nodes if n.startswith(("figures/", "tables/"))]
    for target in targets:
        output = nodes[target].outputs[0]
        text = (
            output.with_suffix(".md").read_text()
            if output.suffix == ".pdf"
            else output.read_text()
        )
        assert "{{" not in text and "pending" not in text.lower()
        record = json.loads(output.with_suffix(".provenance.json").read_text())
        assert len(record["git_commit"]) == 40 and all(
            i["sha256"] for i in record["inputs"]
        )
    table = nodes["tables/si_table_agreement"].outputs[0].read_text()
    assert "| All features, pooled | 0.70 |" in table
    assert nodes["tables/table1_citations"].outputs[0].with_suffix(".tex").exists()


def test_without_labels_figures_draw_and_tables_wait(fake_root, tmp_path, monkeypatch):
    shutil.copytree(fake_root / "search" / "runs", tmp_path / "search" / "runs")
    monkeypatch.setenv("PF_RESULTS_DATA", str(tmp_path))
    monkeypatch.setenv("PF_RESULTS_OUTPUT", str(tmp_path / "output"))
    for step in STEPS[: STEPS.index("labels")]:
        run.run(f"search/preprocess/{step}")
    run.run_all()
    nodes = dag.load()
    assert "Pending" in nodes["figures/fig2"].outputs[0].with_suffix(".md").read_text()
    assert not nodes["tables/table1_citations"].outputs[0].exists()


def test_a_unit_without_frames_or_stats_names_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_RESULTS_DATA", str(tmp_path))
    monkeypatch.setenv("PF_RESULTS_OUTPUT", str(tmp_path / "output"))
    with pytest.raises(FileNotFoundError, match="chains.parquet"):
        run.run("search/units/loop_vs_baselines")
