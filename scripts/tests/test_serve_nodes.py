"""The DAIS model server's launch lines (infra/dais/common.sh serve_model) on
one node and across nodes, without a GPU: apptainer, srun, taskset and module
are stubs that print their command line. The job scripts run under DAIS's
bash 4.4; an older bash (macOS's 3.2) skips these tests."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures" / "serve_model"


def bash_version():
    out = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"],
                         capture_output=True, text=True).stdout.split()
    return tuple(int(x) for x in out)


pytestmark = pytest.mark.skipif(bash_version() < (4, 4),
                                reason="the DAIS job scripts need bash >= 4.4")

STUBS = r"""
module() { :; }
apptainer() { printf '%q ' apptainer "$@"; echo; }
srun() { printf '%q ' srun "$@"; echo; }
taskset() { printf 'taskset %q %q ' "$1" "$2"; shift 2; "$@"; }
nvidia-smi() { [ -n "${NVSMI:-}" ] && echo "$NVSMI"; }
export -f apptainer srun taskset nvidia-smi
"""


def serve(tmp_path, env, body):
    """Run `body` after sourcing common.sh in a job-like environment; its
    stdout, stderr and exit code, with the port and the folder normalised."""
    script = (STUBS + 'source "$REPO/infra/dais/common.sh"\ninit_run > /dev/null\n'
              + body)
    base = {"PATH": "/usr/bin:/bin", "USER": "u", "REPO": str(ROOT),
            "SLURM_SUBMIT_DIR": str(ROOT),
            "PF_SCRATCH": f"{tmp_path}/scratch", "HF_HOME": "/models",
            "SLURM_JOB_NAME": "t", "SLURM_JOB_ID": "1", "CUDA_VISIBLE_DEVICES": "0,1"}
    r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + script],
                       env={**base, **env}, capture_output=True, text=True)

    def norm(text):
        text = re.sub(r"--(master-)?port [0-9]+", r"--\1port PORT", text)
        return text.replace(str(tmp_path), "OUT")
    return norm(r.stdout), norm(r.stderr), r.returncode


@pytest.mark.parametrize("profile", ["default", "deepseek-v4.1-flash-1017"])
def test_one_node_is_the_old_command_line(tmp_path, profile):
    env = {} if profile == "default" else {"MODEL_PROFILE": profile}
    out, err, rc = serve(tmp_path, env, 'SERVER_CPUS=0-3 serve_model 0.90 2 '
                         '"$PF_RUN/vllm.log" --extra-arg\nwait\n'
                         'cat "$PF_RUN"/vllm*.log\necho "pids ${#SERVER_PIDS[@]}"')
    assert rc == 0, err
    log, pids = out.rsplit("pids ", 1)
    assert log == (FIXTURES / f"{profile}.txt").read_text()
    assert pids.strip() == "1"


TWO = {"MODEL_PROFILE": "kimi-k3.1-pro", "SERVE_DRY_RUN": "1",
       "SERVER_NODES_OVERRIDE": "nodeA nodeB", "SERVER_HEAD_IP": "10.0.0.1",
       "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}


def test_two_nodes_start_a_head_and_a_headless_worker(tmp_path):
    out, err, rc = serve(tmp_path, TWO, 'serve_model 0.90 8 "$PF_RUN/vllm.log" --x')
    assert rc == 0, err
    log = "OUT/scratch/runs/t.1/vllm.node1.log"
    head, worker = out.split(f"worker 1 on nodeB, log {log}:")
    assert head.startswith("head on nodeA")
    common = ("--tensor-parallel-size 8", "--pipeline-parallel-size 2", "--nnodes 2",
              "--master-addr 10.0.0.1", "--master-port PORT",
              "--distributed-executor-backend mp", "--bind /dev/infiniband",
              "NCCL_SOCKET_IFNAME=ib0", "GLOO_SOCKET_IFNAME=ib0", "--x",
              "vllm serve moonshotai/Kimi-K3.1-Pro --revision 80aff651")
    for part in common:
        assert part in head and part in worker, part
    assert "--node-rank 0" in head and "--headless" not in head
    assert "--port PORT" in head and "VLLM_HOST_IP=10.0.0.1" in head
    assert worker.strip().startswith(
        "srun --nodes=1 --ntasks=1 --nodelist=nodeB --overlap")
    assert "/bin/bash -c" in worker
    assert worker.rstrip().endswith("--node-rank 1 --headless")
    assert "--gres=gpu:8" in worker and "home.node1" in worker
    assert "--host" not in worker and "VLLM_API_KEY" not in worker


def test_too_few_nodes_fail_clearly(tmp_path):
    env = {**TWO, "SERVER_NODES_OVERRIDE": "nodeA"}
    out, err, rc = serve(tmp_path, env, 'serve_model 0.90 8 "$PF_RUN/vllm.log"')
    assert rc != 0 and "head on" not in out
    assert "spans 2 nodes" in err and "this job has 1 (nodeA)" in err and "-N 2" in err


def test_one_node_needs_no_node_list(tmp_path):
    env = {**TWO, "SERVER_NODES": "1", "SERVER_NODES_OVERRIDE": ""}
    out, err, rc = serve(tmp_path, env, 'serve_model 0.90 8 "$PF_RUN/vllm.log"')
    assert rc == 0, err
    assert "worker" not in out and "--nnodes" not in out and "infiniband" not in out


SHARED = {"NVSMI": "9.0", "VLLM_CACHE_SEED": ""}


def shared_env(tmp_path, **extra):
    return {**SHARED, "VLLM_CACHE_SHARED": f"{tmp_path}/shared", **extra}


def test_a_shared_cache_is_per_image_and_gpu_at_a_fixed_path(tmp_path):
    env = shared_env(tmp_path, SERVE_DRY_RUN="1")
    out, err, rc = serve(tmp_path, env, 'serve_model 0.90 2 "$PF_RUN/vllm.log"')
    assert rc == 0, err
    assert "vLLM cache: OUT/shared/vllm_vllm-openai_v0.25.1/sm90 (shared" in out
    assert "--bind OUT/shared/vllm_vllm-openai_v0.25.1/sm90:/vllm-cache" in out
    for part in ("XDG_CACHE_HOME=/vllm-cache", "VLLM_CACHE_ROOT=/vllm-cache/vllm",
                 "TRITON_CACHE_DIR=/vllm-cache/triton",
                 "TILELANG_CACHE_DIR=/vllm-cache/tilelang",
                 "VLLM_CONFIG_ROOT=/vllm-cache/config",
                 "--config OUT/scratch/runs/t.1/home/.vllm_serve.yaml"):
        assert part in out, part
    assert "VLLM_API_KEY" not in out and "/scratch/cache" not in out


def key_files(tmp_path):
    """Every file under the test's folders that holds the job's key."""
    key = next(tmp_path.glob("scratch/runs/*/api_key")).read_text().strip()
    return {p for p in tmp_path.rglob("*") if p.is_file() and key in p.read_text(errors="replace")}


@pytest.mark.parametrize("profile, via_config", [("default", True),
                                                 ("deepseek-v4.1-flash-1017", False)])
def test_the_key_is_only_in_the_key_files(tmp_path, profile, via_config):
    # v0.25.1 hashes the key into its compile cache: a config file; v0.34
    # ignores it there: the environment, as without a shared cache
    env = shared_env(tmp_path)
    if profile != "default":
        env["MODEL_PROFILE"] = profile
    out, err, rc = serve(tmp_path, env, 'serve_model 0.90 2 "$PF_RUN/vllm.log"\nwait')
    assert rc == 0, err
    run = next(tmp_path.glob("scratch/runs/*"))
    allowed = {run / "api_key", run / "auth_header"} | (
        {run / "home/.vllm_serve.yaml"} if via_config else set())
    assert key_files(tmp_path) == allowed
    assert all(oct(p.stat().st_mode & 0o777) == "0o600" for p in allowed)
    log = (run / "vllm.log").read_text()
    assert ("--config" in log) == via_config
    if via_config:
        assert oct((run / "vllm.log").stat().st_mode & 0o777) == "0o600"
        assert (run / "home/.vllm_serve.yaml").read_text().startswith("api-key: '")


def test_kimi_caches_follow_the_shared_folder(tmp_path):
    out, err, rc = serve(tmp_path, {**TWO, **shared_env(tmp_path)},
                         'serve_model 0.90 8 "$PF_RUN/vllm.log" --x')
    assert rc == 0, err
    assert "HF_MODULES_CACHE=/vllm-cache/hf_modules" in out
    assert "TIKTOKEN_CACHE_DIR=/vllm-cache/tiktoken" in out
    assert "/scratch/cache" not in out


@pytest.mark.parametrize("case, setup, message", [
    ("unknown GPU", "", "no compute capability"),
    ("umask", "umask 002", "umask"),
    ("group-writable", 'mkdir -p "$VLLM_CACHE_SHARED"; chmod 775 "$VLLM_CACHE_SHARED"',
     "others can write"),
    ("relative", "VLLM_CACHE_SHARED=rel/cache", "absolute path"),
])
def test_an_unsafe_shared_cache_is_refused(tmp_path, case, setup, message):
    env = shared_env(tmp_path, SERVE_DRY_RUN="1")
    if case == "unknown GPU":
        env["NVSMI"] = ""
    out, err, rc = serve(tmp_path, env, setup + '\nserve_model 0.90 2 "$PF_RUN/vllm.log"')
    assert rc != 0 and message in err and "head on" not in out


def test_the_seed_is_fetched_without_write_bits_and_never_over_own_files(tmp_path):
    seed = tmp_path / "seed/vllm_vllm-openai_v0.25.1/sm90"
    (seed / "triton/k").mkdir(parents=True)
    (seed / "triton/k/kernel.cubin").write_text("seed")
    (seed / "triton/k/own.json").write_text("seed")
    own = tmp_path / "shared/vllm_vllm-openai_v0.25.1/sm90/triton/k"
    own.mkdir(parents=True)
    (own / "own.json").write_text("mine")
    for p in (tmp_path / "shared").rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o644)
    (tmp_path / "shared").chmod(0o755)
    env = shared_env(tmp_path, VLLM_CACHE_SEED=f"{tmp_path}/seed")
    out, err, rc = serve(tmp_path, env, 'serve_model 0.90 2 "$PF_RUN/vllm.log"\nwait')
    assert rc == 0, err
    assert "fetched from" in out
    assert (own / "kernel.cubin").read_text() == "seed"
    assert (own / "own.json").read_text() == "mine"
    assert not (own / "kernel.cubin").stat().st_mode & 0o022
    assert (seed / "triton/k/own.json").read_text() == "seed"
    # a seed others can write is refused, and the job goes on
    (seed / "triton/k/kernel.cubin").chmod(0o666)
    (own / "kernel.cubin").unlink()
    out, err, rc = serve(tmp_path, env, 'serve_model 0.90 2 "$PF_RUN/vllm.log"\nwait')
    assert rc == 0, err
    assert "not fetched" in out and not (own / "kernel.cubin").exists()


def test_a_published_seed_is_readable_by_everyone_and_writable_by_none(tmp_path):
    # libraries write some cache files 600 (FlashInfer's autotune configs) and
    # CUDA's nv_compute folder 700: the seed must still be readable by others
    live = tmp_path / "live/vllm_vllm-openai_v0.34.0/sm100"
    (live / "nv_compute/x").mkdir(parents=True)
    (live / "nv_compute/x/blob").write_text("b")
    (live / "vllm/flashinfer_autotune_cache").mkdir(parents=True)
    conf = live / "vllm/flashinfer_autotune_cache/autotune_configs_dp0_rank0.json"
    conf.write_text("{}")
    conf.chmod(0o600)
    (live / "nv_compute").chmod(0o700)
    (live / "group_writable").write_text("g")
    (live / "group_writable").chmod(0o666)
    r = subprocess.run(["bash", str(ROOT / "infra/dais/publish_vllm_cache.sh"), str(live),
                        str(tmp_path / "seed")], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "USER": "u"})
    assert r.returncode == 0, r.stderr
    seed = tmp_path / "seed/vllm_vllm-openai_v0.34.0/sm100"
    for p in [seed, *seed.rglob("*")]:
        mode = p.stat().st_mode
        assert mode & 0o004 and not mode & 0o022, (p, oct(mode))
        assert not p.is_dir() or mode & 0o001, (p, oct(mode))
    assert (seed / "vllm/flashinfer_autotune_cache/autotune_configs_dp0_rank0.json").exists()
    assert not list((tmp_path / "seed/vllm_vllm-openai_v0.34.0").glob("sm100.*"))
