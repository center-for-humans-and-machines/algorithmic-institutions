"""Model profiles (infra/dais/model_profiles/*.sh) against LOCAL_MODELS, and
the stages files' campaigns against the profiles."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/policy_finder"))
import export_instance as ex  # noqa: E402

PROFILES = sorted((ROOT / "infra/dais/model_profiles").glob("*.sh"))
KEYS = ["MODEL", "MODEL_REV", "VLLM_SIF", "EXPECT_VLLM_TAG", "TOOL_PARSER",
        "REASONING_PARSER", "MAX_MODEL_LEN", "MOE_BACKEND", "SERVER_GPUS",
        "READY_TIMEOUT"]


def profile(path):
    """The variables a profile sets, sourced as common.sh does."""
    script = (f'source "{path}"; ' + "; ".join(f'echo "{k}=${{{k}}}"' for k in KEYS)
              + '; echo "SERVER_NODES=${SERVER_NODES:-}"')
    out = subprocess.run(["bash", "-euc", script], capture_output=True, text=True,
                         check=True, env={"PF_SCRATCH": "/scratch/x", "PATH": "/usr/bin:/bin"})
    return dict(line.split("=", 1) for line in out.stdout.splitlines())


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_a_profile_is_complete_and_matches_its_opencode_entry(path):
    p = profile(path)
    assert all(p[k] for k in KEYS if k != "REASONING_PARSER"), p
    assert len(p["MODEL_REV"]) == 40  # a pinned commit, not a branch
    assert p["VLLM_SIF"].startswith("/scratch/x/images/")
    assert "vllm" in p["EXPECT_VLLM_TAG"]  # a release, a nightly or a build (Kimi)
    # the served name has OpenCode settings, for the context the server serves
    assert p["MODEL"] in ex.LOCAL_MODELS
    assert ex.LOCAL_MODELS[p["MODEL"]]["limit"]["context"] == int(p["MAX_MODEL_LEN"])
    assert int(p["SERVER_NODES"] or 1) >= 1  # a server across nodes (Kimi K3.1 Pro: 2)
    ex.local_model(p["MODEL"])  # raises if the context is too small for compaction


def test_hy4_sampling_and_compaction(monkeypatch):
    p = profile(ROOT / "infra/dais/model_profiles/hy4-fp8.sh")
    monkeypatch.setenv("PF_LLM_CONTEXT", p["MAX_MODEL_LEN"])
    conf = ex.opencode_config({"model": "tencent/Hy4-FP8", "base_url": "u"})
    model = conf["provider"]["local"]["models"]["tencent/Hy4-FP8"]
    # the model card's; the effort is the server's default, not set here
    assert model["options"] == {"temperature": 0.9, "top_p": 1.0}
    # an answer of 65,536 tokens: one step's reasoning was cut at 32,768 in
    # every failed attempt of the first real runs
    assert model["limit"] == {"context": 294912, "input": 294912, "output": 65536}
    # sessions get through a version before OpenCode compacts (they peaked
    # at 120k-133k in the smoke campaigns)
    assert 294912 - conf["compaction"]["reserved"] == 163840


STAGE_FILES = sorted((ROOT / "infra/dais/stages").glob("node-hy4h-*.txt"))


@pytest.mark.parametrize("path", STAGE_FILES, ids=lambda p: p.name)
def test_hy4_stages_run_its_campaigns_at_effort_high(path):
    files = [f.split(":")[0] for line in path.read_text().splitlines()
             if line.startswith("run ") for f in line.split()[4:]]
    assert files
    prefixes = set()
    for f in files:
        camp = yaml.safe_load((ROOT / f).read_text())
        assert camp["model"] == "tencent/Hy4-FP8" and camp["reasoning_effort"] == "high"
        assert camp["base_url"] == "{env:PF_LLM_BASE_URL}"
        assert re.fullmatch(r"pfhy4h\S+", camp["prefix"])
        prefixes.add(camp["prefix"])
    assert len(prefixes) == len(set(files))  # every campaign its own prefix


def test_hy4_real_campaigns_run_by_lineages_within_the_slots():
    path = ROOT / "infra/dais/stages/node-hy4h-real.txt"
    run = next(line for line in path.read_text().splitlines() if line.startswith("run "))
    camps = [yaml.safe_load((ROOT / f.split(":")[0]).read_text())
             for f in run.split()[4:]]
    assert all(c["scheduling"] == "lineages" and c["stop_when_finished"] == 0.75
               for c in camps)
    # each may use all of the job's agent slots (4, hy4-fp8.sh), which cap
    # the total, first come first served: one ending early frees them
    assert all(c["parallel"] >= 4 for c in camps)
