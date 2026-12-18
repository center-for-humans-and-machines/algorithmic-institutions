"""Shared test fixtures for scripts/tests."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _git(cwd, *args, **kwargs):
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        capture_output=True,
        **kwargs,
    )


@pytest.fixture
def working_copy(tmp_path):
    """A git repository of this checkout as it is on disk (its committed tree
    with the uncommitted and new files over it): new_instance.sh archives the
    commit it runs on, so the tests see the code under test, not the last
    commit's."""
    branch = _git(ROOT, "rev-parse", "--abbrev-ref", "HEAD", text=True).stdout.strip()
    repo = tmp_path / "repo"
    if (
        subprocess.run(
            ["git", "clone", "-q", "--shared", "-b", branch, str(ROOT), str(repo)],
            capture_output=True,
        ).returncode
        != 0
    ):
        pytest.skip("this checkout's branch cannot be cloned")
    listed = _git(
        ROOT,
        "ls-files",
        "-z",
        "--modified",
        "--others",
        "--exclude-standard",
        check=True,
    ).stdout.split(b"\0")
    for rel in filter(None, (r.decode() for r in listed)):
        source, target = ROOT / rel, repo / rel
        if os.path.lexists(source):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target, follow_symlinks=False)
        elif os.path.lexists(target):
            target.unlink()
    _git(repo, "add", "-A", check=True)
    _git(repo, "commit", "-q", "--allow-empty", "-m", "the working tree", check=True)
    return repo
