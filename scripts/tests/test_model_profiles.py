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


def test_the_profiles_are_the_four_models():
    assert [p.stem for p in PROFILES] == ["deepseek-v4.1-flash-1017", "glm-5.3",
                                          "hy4-fp8", "mistral-5-flash"]
    assert sorted(ex.LOCAL_MODELS) == ["deepseek-ai/DeepSeek-V4.1-Flash-1017",
                                       "mistralai/NemoChonk-Flash-422B-A24B-Preview",
                                       "tencent/Hy4-FP8", "zai-org/GLM-5.3"]
KEYS = ["MODEL", "MODEL_REV", "VLLM_SIF", "EXPECT_VLLM_TAG", "TOOL_PARSER",
        "REASONING_PARSER", "MAX_MODEL_LEN", "MOE_BACKEND", "SERVER_GPUS",
        "READY_TIMEOUT"]


def profile(path):
    """The variables a profile sets, sourced as common.sh does."""
    script = f'source "{path}"; ' + "; ".join(f'echo "{k}=${{{k}}}"' for k in KEYS)
    out = subprocess.run(["bash", "-euc", script], capture_output=True, text=True,
                         check=True, env={"PF_SCRATCH": "/scratch/x", "PATH": "/usr/bin:/bin"})
    return dict(line.split("=", 1) for line in out.stdout.splitlines())


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_a_profile_is_complete_and_matches_its_opencode_entry(path):
    p = profile(path)
    assert all(p[k] for k in KEYS if k != "REASONING_PARSER"), p
    assert len(p["MODEL_REV"]) == 40  # a pinned commit, not a branch
    assert p["VLLM_SIF"].startswith("/scratch/x/images/")
    assert "vllm" in p["EXPECT_VLLM_TAG"]  # a release or a nightly
    # the served name has OpenCode settings, for the context the server serves
    assert p["MODEL"] in ex.LOCAL_MODELS
    assert ex.LOCAL_MODELS[p["MODEL"]]["limit"]["context"] == int(p["MAX_MODEL_LEN"])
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


