"""common.sh server_progress: the numbers the campaign's server watch compares
to tell a stalled model server (requests running, no token counted)."""

import re
import subprocess
from pathlib import Path

COMMON = Path(__file__).resolve().parents[2] / "infra/dais/common.sh"
FUNC = re.search(r"^server_progress\(\) \{.*?^\}", COMMON.read_text(), re.S | re.M)[0]


def progress(metrics):
    return subprocess.run(["bash", "-c", FUNC + "\nserver_progress"], input=metrics,
                          capture_output=True, text=True, check=True).stdout.split()


def test_reads_the_counters_over_labels():
    metrics = """# HELP vllm:generation_tokens_total Number of generation tokens.
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running_created 1.7e9
vllm:prompt_tokens_total{engine="0",model_name="m"} 1.5e+06
vllm:prompt_tokens_total{engine="1",model_name="m"} 500.0
vllm:generation_tokens_total{engine="0",model_name="m"} 4242.0
"""
    assert progress(metrics) == ["3", "1500500", "4242"]


def test_no_metrics_reads_as_idle():
    assert progress("") == ["0", "0", "0"]
