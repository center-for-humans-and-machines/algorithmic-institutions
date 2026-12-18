"""The run folder: where the policy finder keeps a run, instead of git.

A run is one folder, PF_RUNS (one per campaign job and model). The pipeline
works in it on cluster scratch and uploads its record to S3; git holds the
code only (docs/plans/repo-restructure.md, "Run folders"):

    <run>/
      manifest.json          when, the code commit, whether the checkout was
                             clean, the host (init); the campaigns (annotate)
      code/                  the code repository at that commit (git archive)
      chains/<name>/
        index.json           the chain's recorded files: repo path -> sha256,
                             the version that holds them, their place there
        versions/<stem>/     one version: manifest.json, instance.json,
                             rule/, notes/, scripts/, sims/configs/,
                             sims/sweep/ (final/ under it), traces/,
                             state.json, pipeline.log, report.md
      campaign/              the campaign's state and logs
      worktrees/ exports/ local_cluster/ locks/    working folders, not archived

  init(run, main)         code/ and manifest.json, once per run, under a lock:
                          'git archive' of PF_BASE (a commit, default the
                          checkout's HEAD). A later call keeps the run's code
                          and warns if the checkout has moved on.
  new_chain(run, name)    worktrees/<name> (PF_WORKTREE_ROOT overrides the
                          folder): the paths of instance_paths copied from
                          code/, and any files the chain recorded.
  record(run, name, stem, paths)
                          the given repo paths copied from the working folder
                          into versions/<stem>/, their hashes into its
                          manifest and the chain's index. A recorded file is
                          never rewritten (an error), but for the chain's
                          scripts folder and a final run's sweep.json
                          (REWRITABLE). Returns the record's id, the id of
                          the snapshot of code/ with the chain's files.
  changed(run, name)      the working folder's files that differ from code/
                          or from the index, new and missing ones (git
                          status); ignored files (IGNORED) as git ignored them.
  restore(run, name, paths)
                          paths back to their recorded state (git checkout,
                          reset --hard, clean).
  archive_version(run, name, stem)
                          the side files beside the working folder (state,
                          log, report, transcripts) and the instance file
                          copied into the version folder, its manifest
                          completed. Safe to call again.
  sync(run, stem=None)    manifest.json, code/, the chains' version folders
                          (or one version's) and campaign/ uploaded to
                          $PF_S3_URI/<run folder name>/ (below).

Uploads: 'aws s3 sync' or 's3cmd sync' (PF_S3_TOOL, aws or s3cmd;
default whichever is on PATH). The aws CLI reads AWS_ENDPOINT_URL and its
usual credentials; s3cmd its ~/.s3cfg. Without PF_S3_URI nothing is
uploaded. A failed upload is reported, never raised. *.parquet (the sims'
per-round data) is not recorded, so not uploaded, unless PF_ARCHIVE_PARQUET=1.

Standard library only: it runs on a cluster python without packages.

Usage:
    python scripts/policy_finder/run_store.py init <run> [<checkout>]
    python scripts/policy_finder/run_store.py new-chain <run> <name>
    python scripts/policy_finder/run_store.py record <run> <name> <stem> <path>...
    python scripts/policy_finder/run_store.py changed <run> <name>
    python scripts/policy_finder/run_store.py restore <run> <name> [<path>...]
    python scripts/policy_finder/run_store.py archive-version <run> <name> <stem>
    python scripts/policy_finder/run_store.py sync <run> [--stem STEM]
"""

import argparse
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[1]
#: What a working folder holds of the code (gitignore-style patterns)
INSTANCE_PATHS = "scripts/policy_finder/instance_paths"
RULES = "configs/managers/rule_based"
NOTES = "notes/policy_finder"
SCRIPTS = "scripts/policy_finder"
SIM_CONFIGS = "configs/simulation/policy_finder"
SIM_OUT = "plots/simulation/policy_finder"
#: git archive without Git LFS (local_cluster's snapshots did the same)
NO_LFS = (
    "-c",
    "filter.lfs.smudge=",
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.required=false",
)
#: Files never recorded nor reported as new, as the repository's .gitignore
#: had them: the instance file, caches, the data copied in and the logs
IGNORED_PATHS = (".claude/policy_finder.json",)
IGNORED_NAMES = ("__pycache__", ".ipynb_checkpoints", ".DS_Store")
IGNORED_SUFFIXES = (".pyc", ".csv", ".parquet", ".pt", ".log", "_cache.pkl")
#: The side files of a version beside the working folders, and their names in
#: the version folder
SIDE_FILES = {
    "state.json": "state.json",
    "pipeline.log": "pipeline.log",
    "report.md": "report.md",
}


class RunStoreError(Exception):
    pass


# -- helpers -----------------------------------------------------------------


def _say(message):
    print(f"run_store: {message}", file=sys.stderr, flush=True)


def sha256(path):
    """A file's sha256; a symlink's of its target path."""
    h = hashlib.sha256()
    if os.path.islink(path):
        h.update(os.readlink(path).encode())
        return h.hexdigest()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot_id(commit, hashes):
    """The id of the code at 'commit' with files laid over it ({repo path:
    sha256}): a record's id, and its snapshot's (local_cluster.snapshot)."""
    h = hashlib.sha256(f"{commit}\n".encode())
    for path in sorted(hashes):
        h.update(f"{path}\0{hashes[path]}\n".encode())
    return h.hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    """Through a rename: a reader sees the old file or the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def copy_file(source, target):
    """A real copy (never a link into code/), through a rename."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    if os.path.lexists(tmp):
        os.remove(tmp)
    if os.path.islink(source):
        os.symlink(os.readlink(source), tmp)
    else:
        shutil.copy2(source, tmp)
    if os.path.isdir(target) and not os.path.islink(target):
        shutil.rmtree(target)
    os.replace(tmp, target)


@contextlib.contextmanager
def _lock(path):
    """A POSIX lock (GPFS honours it across nodes; flock it may not)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        fcntl.lockf(handle, fcntl.LOCK_EX)
        yield


def walk_files(root):
    """The repo paths of the files (and symlinks) under 'root', sorted."""
    root = str(root)
    out = []
    for folder, dirs, files in os.walk(root):
        for d in list(dirs):
            if os.path.islink(os.path.join(folder, d)):
                dirs.remove(d)
                files.append(d)
        for f in files:
            out.append(
                os.path.relpath(os.path.join(folder, f), root).replace(os.sep, "/")
            )
    return sorted(out)


def ignored(path):
    """Is a repo path one git ignored here (IGNORED_*; *.parquet is recorded
    with PF_ARCHIVE_PARQUET=1)?"""
    if path in IGNORED_PATHS:
        return True
    parts = path.split("/")
    if any(p in IGNORED_NAMES for p in parts):
        return True
    if path.endswith(".parquet") and os.environ.get("PF_ARCHIVE_PARQUET") == "1":
        return False
    return path.endswith(IGNORED_SUFFIXES)


def _under(path, prefix):
    prefix = prefix.strip("/")
    return (
        not prefix or prefix == "." or path == prefix or path.startswith(prefix + "/")
    )


def _git(main, *args):
    result = subprocess.run(
        ["git", "-C", str(main), *args], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RunStoreError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


# -- the paths of a run ------------------------------------------------------


def worktree_root(run):
    return Path(os.environ.get("PF_WORKTREE_ROOT") or Path(run) / "worktrees")


def worktree(run, name, wt=None):
    return Path(wt) if wt else worktree_root(run) / name


def chain_dir(run, name):
    return Path(run) / "chains" / name


def version_dir(run, name, stem):
    return chain_dir(run, name) / "versions" / stem


def manifest(run):
    """The run's manifest; RunStoreError without one (init first)."""
    found = read_json(Path(run) / "manifest.json")
    if not found or not (Path(run) / "code").is_dir():
        raise RunStoreError(
            f"{run} is no run folder (no manifest.json or code/): " "init it first"
        )
    return found


def index(run, name):
    return read_json(chain_dir(run, name) / "index.json", {"files": {}})


# -- instance_paths ----------------------------------------------------------


def parse_patterns(text):
    """instance_paths' patterns: [(include?, segments, folders only?)].

    The limited gitignore syntax the file uses: every pattern anchored
    (a leading /), '*' within one path segment, a trailing / for folders,
    ! to exclude; later lines win. Anything else is refused."""
    patterns = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line or line.startswith("#"):
            continue
        include = not line.startswith("!")
        body = line if include else line[1:]
        if not body.startswith("/") or body == "/":
            raise ValueError(f"instance_paths: {line!r} is not anchored (a leading /)")
        if "**" in body or "\\" in body:
            raise ValueError(
                f"instance_paths: {line!r}: ** and escapes are not supported"
            )
        folder = body.endswith("/")
        patterns.append((include, body.strip("/").split("/"), folder))
    return patterns


def included(patterns, path):
    """Is repo path 'path' (a file) in the working folder? As git's sparse
    checkout decides in non-cone mode: the file itself, then each folder above
    it, the deepest level with a matching pattern decides, the last matching
    pattern of that level wins; nothing matching: not included."""
    parts = path.split("/")
    for depth in range(len(parts), 0, -1):
        is_folder = depth < len(parts)
        decision = None
        for include, segments, folder in patterns:
            if folder and not is_folder:
                continue
            if len(segments) == depth and all(
                fnmatch.fnmatchcase(p, s) for p, s in zip(parts[:depth], segments)
            ):
                decision = include
        if decision is not None:
            return decision
    return False


def code_files(run):
    """{repo path: file in code/} of what a working folder holds of the code."""
    code = Path(run) / "code"
    patterns = parse_patterns((code / INSTANCE_PATHS).read_text())
    return {rel: code / rel for rel in walk_files(code) if included(patterns, rel)}


# -- init and new_chain ------------------------------------------------------


def init(run, main=MAIN, commit=None):
    """The run's code/ and manifest.json, once; the manifest.

    'commit' (default PF_BASE, else HEAD) of checkout 'main' is archived into
    code/. A later call keeps the run's code, and warns when the checkout's
    commit is another."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    want = commit or os.environ.get("PF_BASE") or "HEAD"
    sha = _git(main, "rev-parse", "--verify", f"{want}^{{commit}}").strip()
    with _lock(run / "locks" / "run_store.lock"):
        found = read_json(run / "manifest.json")
        if found and (run / "code").is_dir():
            if found.get("commit") != sha:
                _say(
                    f"the run keeps its code at {found.get('commit', '?')[:12]}; "
                    f"the checkout is at {sha[:12]} ({want})"
                )
            return found
        partial = run / f".code.{os.getpid()}"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir()
        archive = subprocess.Popen(
            ["git", "-C", str(main), *NO_LFS, "archive", "--format=tar", sha],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        untar = subprocess.run(
            ["tar", "-x", "-C", str(partial)], stdin=archive.stdout, capture_output=True
        )
        archive.stdout.close()
        err = archive.stderr.read().decode(errors="replace")
        if archive.wait() != 0 or untar.returncode != 0:
            shutil.rmtree(partial, ignore_errors=True)
            raise RunStoreError(
                f"git archive of {sha[:12]} failed: {err}"
                f"{untar.stderr.decode(errors='replace')}"
            )
        shutil.rmtree(run / "code", ignore_errors=True)  # a half-made one (lock held)
        os.replace(partial, run / "code")
        status = _git(main, "status", "--porcelain", "--untracked-files=no")
        found = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "commit": sha,
            "ref": want,
            # the checkout's tracked files unchanged (the archive is the
            # commit's either way)
            "clean": not status.strip(),
            "host": socket.gethostname(),
        }
        write_json(run / "manifest.json", found)
        return found


def annotate(run, key, value):
    """Merge {key: value} into the run's manifest (the campaigns, say)."""
    with _lock(Path(run) / "locks" / "run_store.lock"):
        found = manifest(run)
        if isinstance(value, dict) and isinstance(found.get(key), dict):
            value = {**found[key], **value}
        found[key] = value
        write_json(Path(run) / "manifest.json", found)


def new_chain(run, name, wt=None):
    """The chain's working folder: the code's instance_paths and the files
    the chain recorded, as plain copies. The folder must not exist."""
    manifest(run)
    target = worktree(run, name, wt)
    if os.path.lexists(target):
        raise RunStoreError(f"{target} already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial.{os.getpid()}")
    shutil.rmtree(partial, ignore_errors=True)
    for rel, source in expected(run, name).items():
        copy_file(source, partial / rel)
    partial.mkdir(parents=True, exist_ok=True)
    os.replace(partial, target)
    return target


# -- record ------------------------------------------------------------------


def layout(name, stem, path):
    """Where repo path 'path' of version 'stem' of chain 'name' goes in the
    version folder; RunStoreError for a path a version does not record."""
    if path == f"{RULES}/{stem}.yml":
        return f"rule/{stem}.yml"
    if path == f"{NOTES}/{stem}.md":
        return f"notes/{stem}.md"
    places = (
        (f"{SCRIPTS}/{name}/", "scripts/"),
        (f"{SIM_OUT}/{stem}_sweep/", "sims/sweep/"),
    )
    for prefix, place in places:
        if path.startswith(prefix) and len(path) > len(prefix):
            return place + path[len(prefix) :]
    folder, _, base = path.rpartition("/")
    if folder == SIM_CONFIGS and base.startswith(f"{stem}_sweep"):
        return f"sims/configs/{base}"
    raise RunStoreError(f"{path} is not a file version {stem} of {name} records")


#: A version with one of these states is finished: its files are frozen
FINAL_STATES = ("scored", "failed")


def rewritable(name, stem, path):
    """May a file of a finished version be recorded again with other content?
    The chain's scripts folder (shared by its versions), and a final run's
    sweep.json, which 'generate_sim_config.py --score-final' rewrites in
    place. A version still running may record its own files again: a step
    that is redone after a kill writes them again."""
    return (
        path.startswith(f"{SCRIPTS}/{name}/")
        or path == f"{SIM_OUT}/{stem}_sweep/final/sweep.json"
    )


def _files_of(wt, path):
    """The files to record of repo path 'path' in the working folder."""
    full = wt / path
    if os.path.islink(full) or full.is_file():
        return [path]
    if full.is_dir():
        return [
            f"{path.rstrip('/')}/{rel}"
            for rel in walk_files(full)
            if not ignored(f"{path.rstrip('/')}/{rel}")
        ]
    raise RunStoreError(f"no {path} in {wt}")


def record(run, name, stem, paths, wt=None):
    """Copy 'paths' (repo paths, files or folders) of the working folder into
    the version folder; returns the record's id."""
    found = manifest(run)
    wt = worktree(run, name, wt)
    paths = [p.strip("/") for p in paths]
    vdir = version_dir(run, name, stem)
    with _lock(chain_dir(run, name) / ".lock"):
        idx = index(run, name)
        files = idx.setdefault("files", {})
        vman = read_json(vdir / "manifest.json", {})
        vfiles = vman.setdefault("files", {})
        frozen = vman.get("status") in FINAL_STATES
        todo = {}
        for path in paths:
            for rel in _files_of(wt, path):
                place = layout(name, stem, rel)
                digest = sha256(wt / rel)
                old = files.get(rel)
                if (
                    old
                    and old["sha256"] != digest
                    and (frozen or old["version"] != stem)
                    and not rewritable(name, stem, rel)
                ):
                    raise RunStoreError(
                        f"{rel} was recorded by {old['version']} with other "
                        "content: a finished version's file is not rewritten"
                    )
                todo[rel] = (place, digest)
        # the scripts folder as this version leaves it: files it removed go
        scripts = f"{SCRIPTS}/{name}"
        if any(p == scripts for p in paths):
            for rel in [
                r for r in files if r.startswith(scripts + "/") and r not in todo
            ]:
                del files[rel]
            for rel in [
                r for r in vfiles if r.startswith(scripts + "/") and r not in todo
            ]:
                (vdir / vfiles.pop(rel)["path"]).unlink(missing_ok=True)
        for rel, (place, digest) in sorted(todo.items()):
            copy_file(wt / rel, vdir / place)
            vfiles[rel] = {"sha256": digest, "path": place}
            files[rel] = {"sha256": digest, "version": stem, "path": place}
        vman.setdefault("name", name)
        vman.setdefault("stem", stem)
        write_json(vdir / "manifest.json", vman)
        write_json(chain_dir(run, name) / "index.json", idx)
        return snapshot_id(found["commit"], {r: e["sha256"] for r, e in files.items()})


def snapshot_source(run, name):
    """(code/, the code commit, {repo path: recorded file}) of the chain: what
    local_cluster.snapshot builds a snapshot from; its id is the last
    record's."""
    found = manifest(run)
    files = {
        rel: chain_dir(run, name) / "versions" / e["version"] / e["path"]
        for rel, e in index(run, name)["files"].items()
    }
    return Path(run) / "code", found["commit"], files


def version_files(run, name, stem):
    """{repo path: file} of what version 'stem' recorded ({} if nothing)."""
    vdir = version_dir(run, name, stem)
    vman = read_json(vdir / "manifest.json", {})
    return {rel: vdir / e["path"] for rel, e in (vman.get("files") or {}).items()}


# -- changed and restore -----------------------------------------------------


def expected(run, name):
    """{repo path: the file it should be}: the code's instance_paths, with the
    chain's recorded files over them."""
    out = code_files(run)
    out.update(snapshot_source(run, name)[2])
    return out


def _differs(path, source):
    if os.path.islink(path) or os.path.islink(source):
        return not (
            os.path.islink(path)
            and os.path.islink(source)
            and os.readlink(path) == os.readlink(source)
        )
    if os.path.getsize(path) != os.path.getsize(source):
        return True
    return sha256(path) != sha256(source)


def changed(run, name, wt=None):
    """[(status, repo path)] of the working folder against its recorded state:
    "modified", "deleted", or "new" (not ignored). Sorted by path."""
    wt = worktree(run, name, wt)
    if not wt.is_dir():
        raise RunStoreError(f"no working folder at {wt}")
    want = expected(run, name)
    have = set(walk_files(wt))
    out = []
    for rel in sorted(have | set(want)):
        if rel in want:
            if rel not in have:
                out.append(("deleted", rel))
            elif _differs(wt / rel, want[rel]):
                out.append(("modified", rel))
        elif not ignored(rel):
            out.append(("new", rel))
    return out


def restore(run, name, paths=None, wt=None):
    """Put 'paths' (repo paths) of the working folder back to their recorded
    state: files not recorded under them removed, changed and missing ones
    copied back. Without paths, the whole folder, keeping ignored files (the
    instance file, the sims' data) as 'git clean' would; given paths are
    restored whole. Returns the paths it changed."""
    wt = worktree(run, name, wt)
    want = expected(run, name)
    keep_ignored = not paths
    touched = []
    for prefix in paths or [""]:
        prefix = prefix.strip("/")
        for rel in walk_files(wt):
            if (
                _under(rel, prefix)
                and rel not in want
                and not (keep_ignored and ignored(rel))
            ):
                os.remove(wt / rel)
                touched.append(rel)
        for rel, source in want.items():
            if _under(rel, prefix) and (
                not os.path.lexists(wt / rel) or _differs(wt / rel, source)
            ):
                copy_file(source, wt / rel)
                touched.append(rel)
        top = wt / prefix
        if prefix and top.is_dir() and not top.is_symlink():
            for folder, _, _ in sorted(os.walk(top), key=lambda x: -len(x[0])):
                with contextlib.suppress(OSError):
                    os.rmdir(folder)  # only empty ones
    return sorted(set(touched))


# -- archive_version ---------------------------------------------------------


def _version_number(stem):
    match = re.search(r"-v(\d+)$", stem)
    return int(match.group(1)) if match else 1


def archive_version(run, name, stem, wt=None):
    """Copy a version's side files and instance file into its folder and
    complete its manifest: name, version, parent (the version it changes:
    the instance's base_version, else the previous version), mode, setting,
    model, status, score. Safe to call repeatedly."""
    wt = worktree(run, name, wt)
    side = wt.parent
    vdir = version_dir(run, name, stem)
    vdir.mkdir(parents=True, exist_ok=True)
    for suffix, target in SIDE_FILES.items():
        source = side / f"{stem}.{suffix}"
        if source.is_file():
            copy_file(source, vdir / target)
    traces = side / f"{stem}.transcripts"
    if traces.is_dir():
        for rel in walk_files(traces):
            copy_file(traces / rel, vdir / "traces" / rel)
    conf = read_json(wt / ".claude/policy_finder.json", {})
    if conf.get("rule_name", name) == stem and conf:
        write_json(vdir / "instance.json", conf)
    instance = read_json(vdir / "instance.json", {})
    state = read_json(vdir / "state.json", {})
    version = int(instance.get("version") or _version_number(stem))
    previous = None
    if version > 1:
        previous = name if version == 2 else f"{name}-v{version - 1}"
    with _lock(chain_dir(run, name) / ".lock"):
        vman = read_json(vdir / "manifest.json", {})
        vman.update(
            {
                "name": name,
                "stem": stem,
                "version": version,
                "parent": instance.get("base_version") or previous,
                "mode": instance.get("mode", "free"),
                "setting": instance.get("setting", "exp2"),
                "model": instance.get("model"),
                "status": state.get("status"),
                "score": (state.get("data") or {}).get("score"),
            }
        )
        vman.setdefault("files", {})
        write_json(vdir / "manifest.json", vman)
    return vdir


# -- sync --------------------------------------------------------------------


def s3_tool():
    """PF_S3_TOOL, else aws or s3cmd, whichever is on PATH; None if neither."""
    tool = os.environ.get("PF_S3_TOOL")
    if tool:
        return tool
    return next((t for t in ("aws", "s3cmd") if shutil.which(t)), None)


def sync_items(run, stem=None):
    """[(local file or folder, path under the run's S3 prefix)] to upload."""
    run = Path(run)
    items = [(run / "manifest.json", "manifest.json"), (run / "code", "code")]
    for chain in sorted((run / "chains").glob("*")):
        versions = chain / "versions"
        if stem is None:
            if versions.is_dir():
                items.append((versions, f"chains/{chain.name}/versions"))
        elif (versions / stem).is_dir():
            items.append((versions / stem, f"chains/{chain.name}/versions/{stem}"))
        else:
            continue
        if (chain / "index.json").is_file():
            items.append((chain / "index.json", f"chains/{chain.name}/index.json"))
    if stem is None and (run / "campaign").is_dir():
        items.append((run / "campaign", "campaign"))
    return items


def sync_commands(run, uri, tool, stem=None):
    """The upload commands of sync_items under <uri>/<run folder name>/."""
    dest = f"{uri.rstrip('/')}/{Path(run).resolve().name}"
    commands = []
    for local, rel in sync_items(run, stem):
        target = f"{dest}/{rel}"
        folder = local.is_dir()
        if tool == "aws":
            commands.append(
                ["aws", "s3", "sync" if folder else "cp", str(local), target]
            )
        elif tool == "s3cmd":
            commands.append(
                ["s3cmd", "sync", f"{local}/", f"{target}/"]
                if folder
                else ["s3cmd", "put", str(local), target]
            )
        else:
            raise RunStoreError(f"PF_S3_TOOL is aws or s3cmd, not {tool!r}")
    return commands


def _run_command(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=6 * 3600)
    return result.returncode, (result.stdout + result.stderr)[-2000:]


def sync(run, stem=None, log=_say, runner=_run_command):
    """Upload the run (or one version) to $PF_S3_URI/<run folder name>/. True
    if every upload succeeded; never raises."""
    uri = os.environ.get("PF_S3_URI")
    if not uri:
        log("PF_S3_URI is not set: nothing uploaded")
        return False
    try:
        tool = s3_tool()
        if not tool:
            log("no aws or s3cmd on PATH (PF_S3_TOOL): nothing uploaded")
            return False
        commands = sync_commands(run, uri, tool, stem)
        failed = []
        for command in commands:
            code, out = runner(command)
            if code != 0:
                failed.append(
                    f"{' '.join(command[:4])}: exit {code}: {out.strip()[-500:]}"
                )
        what = f"version {stem}" if stem else "the run"
        if failed:
            log(f"upload of {what} failed: " + "; ".join(failed))
            return False
        log(f"uploaded {what} to {uri.rstrip('/')}/{Path(run).resolve().name}/")
        return True
    except Exception as e:  # noqa: BLE001 - an upload never fails the caller
        log(f"upload failed: {type(e).__name__}: {e}")
        return False


# -- the CLI -----------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("run")
    p.add_argument("main", nargs="?", default=str(MAIN))
    p = sub.add_parser("new-chain")
    p.add_argument("run")
    p.add_argument("name")
    p = sub.add_parser("record")
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("stem")
    p.add_argument("paths", nargs="+")
    p = sub.add_parser("changed")
    p.add_argument("run")
    p.add_argument("name")
    p = sub.add_parser("restore")
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("paths", nargs="*")
    p = sub.add_parser("archive-version")
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("stem")
    p = sub.add_parser("sync")
    p.add_argument("run")
    p.add_argument("--stem")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "init":
            print(init(args.run, args.main)["commit"])
        elif args.cmd == "new-chain":
            print(new_chain(args.run, args.name))
        elif args.cmd == "record":
            print(record(args.run, args.name, args.stem, args.paths))
        elif args.cmd == "changed":
            for status, path in changed(args.run, args.name):
                print(f"{status} {path}")
        elif args.cmd == "restore":
            restore(args.run, args.name, args.paths or None)
        elif args.cmd == "archive-version":
            print(archive_version(args.run, args.name, args.stem))
        else:
            return (
                0 if sync(args.run, args.stem) or not os.environ.get("PF_S3_URI") else 1
            )
    except (RunStoreError, ValueError, OSError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
