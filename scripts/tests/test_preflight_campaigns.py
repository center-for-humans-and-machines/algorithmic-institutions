"""preflight.py --campaigns: the model files of the setting's reference
managers; the run folder's code and the S3 upload."""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "policy_finder"
sys.path.insert(0, str(HERE))
SPEC = importlib.util.spec_from_file_location("preflight_t", HERE / "preflight.py")
pf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pf)


def test_reference_models(tmp_path, monkeypatch, capsys):
    camp = tmp_path / "c.yml"
    camp.write_text("prefix: pfsi1-exp1-{env:PF_MODEL_TAG}\nsetting: exp1\n"
                    "mode: single_idea\nn_fresh: 2\ngenerations: 1\n"
                    "model: m/m\nbase_url: http://x\n")
    monkeypatch.setenv("PF_MODEL_TAG", "glm53")
    runs, artifacts = tmp_path / "runs", tmp_path / "artifacts"
    monkeypatch.setattr(pf, "failures", 0)
    pf.check_campaigns([camp], runs, artifacts)
    out = capsys.readouterr().out
    assert pf.failures == 1  # exp1's human-like clone
    assert "prefix pfsi1-exp1-glm53" in out
    assert "23_punishment_autoregressive_v4" in out
    # the clone's file is there
    clone = artifacts / ("behavioral_cloning/23_punishment_autoregressive_v4/model/"
                         "architecture_node+edge.pt")
    clone.parent.mkdir(parents=True)
    clone.write_text("x")
    monkeypatch.setattr(pf, "failures", 0)
    pf.check_campaigns([camp], runs, artifacts)
    assert pf.failures == 0


def test_the_runs_code_and_the_upload(tmp_path, monkeypatch, capsys):
    """A run keeps its code: another checkout commit is a warning; an upload
    needs a tool."""
    monkeypatch.setattr(pf, "git", lambda *a: (0, "c" * 40))
    monkeypatch.setattr(pf, "failures", 0)
    for key in ("PF_BASE", "PF_S3_URI", "PF_S3_TOOL"):
        monkeypatch.delenv(key, raising=False)
    pf.check_run(str(tmp_path))
    assert "a new run" in capsys.readouterr().out and pf.failures == 0
    (tmp_path / "manifest.json").write_text('{"commit": "%s"}' % ("d" * 40))
    pf.check_run(str(tmp_path))
    out = capsys.readouterr().out
    assert "[WARN] the run keeps its code at dddddddd" in out
    assert "[WARN] PF_S3_URI is not set" in out and pf.failures == 0
    monkeypatch.setenv("PF_S3_URI", "s3://b/runs")
    monkeypatch.setattr(pf.run_store, "s3_tool", lambda: None)
    pf.check_run(str(tmp_path))
    assert pf.failures == 1
