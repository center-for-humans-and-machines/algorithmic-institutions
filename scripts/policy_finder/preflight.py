"""Check that a DAIS job can run the policy finder, before its first version.

Run by infra/dais/campaign.slurm.sh, from the repo root:

    python scripts/policy_finder/preflight.py --dais [--campaigns <file> ...]

Each check prints PASS, WARN or FAIL with what to do. Exit code 1 on any FAIL.

It checks PF_RUNS and its folders (made when missing), the base branch, the
git identity, the images with their expected checksums (PF_SIM_SIF,
PF_AGENT_SIF against SIM_SIF_SHA256, AGENT_SIF_SHA256), the weights at the
pinned revision (HF_HOME, MODEL, MODEL_REV), the driver's imports, every
setting's agent data in the checkout and the sweep models in PF_ARTIFACTS,
and write access to the run folders; with --campaigns, the job's campaigns
(check_campaigns).
"""

import argparse
import glob
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import export_instance  # noqa: E402

ROOT = HERE.parents[1]
#: The sim configs the sweep is built from (generate_sim_config.py), whose
#: `artifacts/...` paths every sweep sim loads
SIM_SOURCES = (
    "configs/simulation/manager_testing/25_LEVIN_run1_ah_zero_pairings_batched.yml",
    "configs/simulation/manager_testing/29_EXP1_reference.yml",
)
#: Files the agents are promised beside the settings' agent_data globs (the
#: reference, prompts/reference.md: the reference sims' per-round data, not
#: in git)
PROMISED_DATA = (
    "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/per_round.parquet",
    "plots/simulation/29_EXP1_reference/per_round.parquet",
)

failures = 0


def report(status, what, hint=""):
    global failures
    if status == "FAIL":
        failures += 1
    line = f"[{status}] {what}"
    if hint and status != "PASS":
        line += f"\n         -> {hint}"
    print(line, flush=True)


def git(*args):
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return out.returncode, out.stdout.strip()


def model_paths():
    paths = set()
    for source in SIM_SOURCES:
        f = ROOT / source
        if f.exists():
            paths.update(re.findall(r"(artifacts/[^\s'\"]+)", f.read_text()))
    return sorted(paths)


def check_local():
    pf_runs = os.environ.get("PF_RUNS", "")
    if not pf_runs:
        report("FAIL", "PF_RUNS is not set", "the job sets it (infra/dais/common.sh)")
    elif not os.path.isdir(pf_runs):
        report("FAIL", f"PF_RUNS={pf_runs} is not a folder here", "create it")
    else:
        # worktrees/ and locks/ are made on demand
        exports = os.path.join(pf_runs, "exports")
        os.makedirs(exports, exist_ok=True)
        for path in (pf_runs, exports):
            if os.path.isdir(path) and os.access(path, os.W_OK):
                report("PASS", f"{path} writable")
            else:
                report("FAIL", f"{path} missing or not writable", "check its owner")

    base = os.environ.get("PF_BASE", "main")
    code, sha = git("rev-parse", "--verify", "--quiet", base)
    if code == 0:
        report("PASS", f"base branch {base} ({sha[:8]})")
    else:
        report("FAIL", f"base branch {base} does not exist", "git fetch origin && git branch main origin/main, or set PF_BASE")
    _, name = git("config", "user.name")
    _, email = git("config", "user.email")
    if name and email:
        report("PASS", f"git identity {name} <{email}>")
    else:
        report("WARN" if name else "FAIL", "git user.email is not set: the pipeline commits on instance branches",
               "git config user.email ... in the checkout (infra/dais/README.md)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_dais():
    for var, sha_var in (("PF_SIM_SIF", "SIM_SIF_SHA256"), ("PF_AGENT_SIF", "AGENT_SIF_SHA256")):
        path, want = os.environ.get(var, ""), os.environ.get(sha_var, "")
        if not path or not os.path.isfile(path):
            report("FAIL", f"{var} is not a file: {path!r}", "infra/dais/README.md, Agents on DAIS")
        elif not want:
            report("FAIL", f"{sha_var} is not set", "infra/dais/common.sh sets it")
        elif sha256(path) != want:
            report("FAIL", f"{path} is not the expected image", f"its sha256 should be {want}")
        else:
            report("PASS", f"{var} {path} (sha256 {want[:12]})")

    hf, model, rev = (os.environ.get(v, "") for v in ("HF_HOME", "MODEL", "MODEL_REV"))
    snap = Path(hf, "hub", "models--" + model.replace("/", "--"), "snapshots", rev)
    index = snap / "model.safetensors.index.json"
    if not (hf and model and rev) or not index.is_file():
        report("FAIL", f"no weights of {model!r} at revision {rev!r} under {hf!r}",
               "download them with HF_HOME set (docs/reports/dais_open_weight_setup.md)")
    else:
        files = set(json.loads(index.read_text())["weight_map"].values())
        missing = [f for f in files if not (snap / f).exists()]
        if missing:
            report("FAIL", f"{len(missing)} weight file(s) of {model} missing: {missing[:3]}")
        else:
            report("PASS", f"weights {model}@{rev[:8]}: {len(files)} files")

    bad = []
    for name in ("torch", "numpy", "scipy", "sklearn", "pandas", "yaml"):
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name} ({e})")
    if bad:
        report("FAIL", f"the driver cannot import {', '.join(bad)}", "infra/dais/README.md: the driver's python")
    else:
        report("PASS", f"driver python {sys.executable} imports torch, numpy, scipy, sklearn, pandas, yaml")

    # files, not folders: a reference folder with only its tracked plots
    # passed once although its per_round.parquet was missing
    missing = []
    for pattern in sorted({p for s in export_instance.SETTINGS.values()
                           for p in s["agent_data"]} | set(PROMISED_DATA)):
        files = [f for f in glob.glob(str(ROOT / pattern)) if os.path.isfile(f)]
        if not files:
            missing.append(pattern)
        for f in files:
            with open(f, "rb") as handle:
                if handle.read(40).startswith(b"version https://git-lfs"):
                    missing.append(f"{os.path.relpath(f, ROOT)} (a git-lfs pointer)")
    if missing:
        report("FAIL", f"agent data missing in the checkout: {missing}",
               "copy them from a checkout that has them (docs/large_files.md), or "
               "recreate the reference sims (infra/dais/reference_sims.slurm.sh)")
    else:
        report("PASS", "every setting's agent data in the checkout, files present")
    artifacts = Path(os.environ.get("PF_ARTIFACTS", ROOT / "artifacts"))
    missing = [p for p in model_paths()
               if not (artifacts / os.path.relpath(p, "artifacts")).exists()]
    if missing:
        report("FAIL", f"{len(missing)} sweep model file(s) missing in {artifacts}: {missing[:3]}")
    else:
        report("PASS", f"sweep model files in {artifacts}")

    pf_runs = Path(os.environ.get("PF_RUNS", ""))
    for sub in ("", "exports", "agent_runs", "local_cluster", "worktrees"):
        path = pf_runs / sub
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".preflight"
            probe.write_text("ok\n")
            probe.unlink()
            report("PASS", f"{path} writable")
        except OSError as e:
            report("FAIL", f"{path} not writable: {e}")


def check_campaigns(files, pf_runs=None, artifacts=None):
    """The job's campaigns (--campaigns, campaign.slurm.sh): no lineage of
    theirs has a branch in this checkout that this PF_RUNS does not hold (a
    run under another PF_RUNS: its state is there, and new_instance.sh would
    stop at the first instance), and the managers of the setting's reference
    list (infra/dais/references/<setting>.yml, played by the re-evaluation)
    have their model files."""
    import campaign as campaign_mod

    pf_runs = Path(pf_runs or os.environ.get("PF_RUNS", ""))
    artifacts = Path(artifacts or os.environ.get("PF_ARTIFACTS", ROOT / "artifacts"))
    settings = set()
    for f in files:
        try:
            c = campaign_mod.Campaign(f, pf_runs)
        except campaign_mod.CampaignError as e:
            report("FAIL", f"campaign {f}: {e}")
            continue
        settings.add(c.settings.get("setting", "exp2"))
        foreign = []
        for name in c.lineages():
            code, _ = git("rev-parse", "--verify", "--quiet", f"policy-finder/{name}")
            if code == 0 and not (c.wt_root / name).exists():
                foreign.append(name)
        if foreign:
            report("FAIL", f"campaign {f}: branches policy-finder/{foreign[0]} and"
                   f" {len(foreign) - 1} more exist, but {c.wt_root} has no worktree of"
                   " them (a run under another PF_RUNS)",
                   "resume with that PF_RUNS, or give the campaign a new prefix")
        else:
            report("PASS", f"campaign {f}: prefix {c.settings['prefix']}, no branches"
                   " of another run")
    for setting in sorted(settings):
        path = ROOT / "infra/dais/references" / f"{setting}.yml"
        if not path.exists():
            continue
        import yaml

        refs = yaml.safe_load(path.read_text()) or {}
        missing = [str(spec["path"]) for spec in refs.values()
                   if isinstance(spec, dict) and str(spec.get("path", "")).startswith(
                       "artifacts/")
                   and not (artifacts / Path(spec["path"]).relative_to("artifacts")).exists()]
        if missing:
            report("FAIL", f"references/{setting}.yml: model file(s) missing in"
                   f" {artifacts}: {', '.join(missing)}",
                   "copy them into PF_ARTIFACTS (docs/large_files.md)")
        else:
            report("PASS", f"references/{setting}.yml: its managers' model files in"
                   f" {artifacts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dais", action="store_true", help="a DAIS job (the only kind "
                    "there is; accepted for the job script)")
    ap.add_argument("--campaigns", nargs="*", default=[],
                    help="the job's campaign files: their prefixes and references")
    args = ap.parse_args()
    print("== local")
    check_local()
    print("== DAIS")
    check_dais()
    if args.campaigns:
        print("== campaigns")
        check_campaigns(args.campaigns)
    print(f"\n{'OK' if not failures else f'{failures} check(s) failed'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
