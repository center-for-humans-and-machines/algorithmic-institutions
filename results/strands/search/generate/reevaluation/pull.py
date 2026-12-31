"""Copy the re-evaluation files of every run in node.yml into the local data folder.

python strands/search/generate/reevaluation/pull.py [--source dais|s3]   # from results/

Read only: rsync from DAIS over ssh, or `aws s3 cp` (credentials from the repo's .env).
Slice folders are left out; slices.tsv holds their scores. Rerun to refresh.
Writes pulled.json next to this file (committed): the source and every file's sha256.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from shared import paths  # noqa: E402

FILES = ["lineages.tsv", "versions.tsv", "references.tsv", "summary.json", "slices.tsv"]
FILES += ["resume.json"]


def wanted(run: str, campaign: str) -> list:
    """Paths of a campaign's files relative to its run folder."""
    found = [f"reevaluate/{campaign}/{name}" for name in FILES]
    return found + [f"campaign/{campaign}.rows.json"]


def from_dais(root: str, run: str, files: list, target: Path) -> None:
    listing = "\n".join(files) + "\n"
    command = ["rsync", "-a", "--ignore-missing-args", "--files-from=-"]
    command += ["-e", "ssh -o BatchMode=yes", f"{root}/{run}/", f"{target}/"]
    subprocess.run(command, input=listing, text=True, check=True)


def from_s3(root: str, run: str, files: list, target: Path) -> None:
    env = {
        **os.environ,
        "AWS_ENDPOINT_URL": "https://objectstore.hpccloud.mpcdf.mpg.de",
    }
    for line in (paths.REPO_ROOT / ".env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key.startswith("AWS_") and value:
            env[key.strip()] = value.strip().strip("'\"")
    for name in files:
        command = ["aws", "s3", "cp", "--only-show-errors", f"{root}/{run}/{name}"]
        command.append(str(target / name))
        subprocess.run(command, env=env, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", choices=["dais", "s3"], default="dais")
    source = parser.parse_args().source
    spec = yaml.safe_load((HERE / "node.yml").read_text())
    runs = paths.data_dir() / spec["strand"] / spec["outputs"][0]
    for run, campaigns in spec["params"]["runs"].items():
        files = [f for campaign in campaigns for f in wanted(run, campaign)]
        (runs / run).mkdir(parents=True, exist_ok=True)
        pull = from_dais if source == "dais" else from_s3
        pull(spec["params"][source], run, files, runs / run)
        print(f"{run}: {len(campaigns)} campaign(s)")
    files = sorted(p for p in runs.rglob("*") if p.is_file())
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": spec["params"][source],
        "files": {
            str(p.relative_to(runs)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    (HERE / "pulled.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
