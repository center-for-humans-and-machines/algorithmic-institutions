"""Runner: bring nodes up to date together with what they depend on.

python -m shared.run figures/fig2                    # from results/
python -m shared.run search/preprocess/versions      # a preprocess step, by name only
python -m shared.run all                             # every unit, figure and table
python -m shared.run dag                             # rewrite dag.json

Generate nodes are never run and a preprocess step only when it is named: as
dependencies their outputs must already exist. A unit is recomputed when its derived
frames are present, otherwise its committed stats.json is used. A unit whose node.yml
says what it `awaits` and that has neither is pending: figures draw without it, tables
that need it are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd

from . import dag, paths, style, text
from .dag import Node

# uncommitted changes other than the outputs a run writes (outputs and provenance)
DIRTY = (
    "status",
    "--porcelain",
    "--untracked-files=no",
    "--",
    ".",
    ":(exclude,glob)results/**/output/**",
    ":(exclude)results/strands/search/generate/reevaluation/pulled.json",
)
HOW = {
    "generate": "pull it (the node's pull script) or produce it as its node.yml says",
    "preprocess": "run the step by name",
}


def _code(node: Node) -> ModuleType:
    """The node's module: preprocess.py, unit.py, figure.py or table.py."""
    package = ".".join(node.dir.relative_to(paths.RESULTS_DIR).parts)
    return importlib.import_module(f"{package}.{node.type}")


def _sources(node: Node, nodes: dict) -> dict:
    """The first output of each input node, by the node's folder name."""
    return {nodes[i].dir.name: nodes[i].outputs[0] for i in node.inputs}


def _sha256(path: Path) -> str:
    """Hash of a file, or of the names and hashes of every file in a folder."""
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    lines = [f"{p.relative_to(path)} {_sha256(p)}" for p in files]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=paths.REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _hashed(files: dict) -> list:
    return [
        {"node": i, "file": p.name, "sha256": _sha256(p) if p.exists() else None}
        for i, p in files.items()
    ]


def _record(node: Node, nodes: dict) -> None:
    """Provenance of this run, written next to the node's first output."""
    record = {
        "node": node.id,
        "type": node.type,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git(*DIRTY)),
        "params": node.spec.get("params", {}),
        "inputs": _hashed({i: nodes[i].outputs[0] for i in node.inputs}),
        "outputs": _hashed({node.id: node.outputs[0]}),
    }
    path = node.outputs[0].with_suffix(".provenance.json")
    path.write_text(json.dumps(record, indent=1) + "\n")


def _require(node: Node) -> None:
    missing = [str(p) for p in node.outputs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{node.id}: {missing} missing; {HOW[node.type]}")


def _preprocess(node: Node, nodes: dict) -> None:
    for source in node.inputs:
        _require(nodes[source])
    step = _code(node)
    frame = step.build(_sources(node, nodes), node.spec.get("params", {}))
    frame = step.SCHEMA.validate(frame)
    node.outputs[0].parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(node.outputs[0], index=False)
    _record(node, nodes)


def unit_stats(node: Node, nodes: dict) -> dict:
    """A unit's statistics, computed from its schema-checked derived frames."""
    frames = {
        name: _code(nodes[i]).SCHEMA.validate(pd.read_parquet(path))
        for i, (name, path) in zip(node.inputs, _sources(node, nodes).items())
    }
    stats = _code(node).compute(frames, node.spec.get("params", {}))
    # numpy scalars become numbers, NaN becomes null
    dumped = json.dumps(stats, default=lambda v: v.item())
    return json.loads(dumped, parse_constant=lambda _: None)


def _unit(node: Node, nodes: dict) -> None:
    if all(path.exists() for path in _sources(node, nodes).values()):
        node.outputs[0].parent.mkdir(parents=True, exist_ok=True)
        stats = json.dumps(unit_stats(node, nodes), indent=1, ensure_ascii=False)
        node.outputs[0].write_text(stats + "\n")
        _record(node, nodes)
        print(f"{node.id}: done")
    elif node.outputs[0].exists():
        print(f"{node.id}: derived frames absent, using the committed stats.json")
    elif "awaits" in node.spec:
        print(f"{node.id}: pending, awaits {node.spec['awaits']}")
    else:
        missing = [str(p) for p in _sources(node, nodes).values() if not p.exists()]
        raise FileNotFoundError(
            f"{node.id}: no committed stats.json and {missing} missing"
        )


def _units(node: Node, nodes: dict) -> dict:
    """Each input unit's stats (None while pending) and draw, by unit name."""
    units = {}
    for i, (name, path) in zip(node.inputs, _sources(node, nodes).items()):
        stats = json.loads(path.read_text()) if path.exists() else None
        units[name] = SimpleNamespace(stats=stats, draw=_code(nodes[i]).draw)
    return units


def _render(node: Node, units: dict, **extra: object) -> None:
    stats = {name: unit.stats for name, unit in units.items()}
    rendered = text.render(node.dir / "text.md.j2", {**stats, **extra})
    node.outputs[0].with_suffix(".md").write_text(rendered)


def _figure(node: Node, nodes: dict) -> None:
    units = _units(node, nodes)
    params = node.spec.get("params", {})
    style.save(_code(node).compose(units, params), node.outputs[0])
    _render(node, units)
    _record(node, nodes)
    print(f"{node.id}: done")


def _table(node: Node, nodes: dict) -> None:
    units = _units(node, nodes)
    pending = [name for name, unit in units.items() if unit.stats is None]
    if pending:
        print(f"{node.id}: skipped, {', '.join(pending)} pending")
        return
    frame = _code(node).layout(units, node.spec.get("params", {}))
    node.outputs[0].parent.mkdir(parents=True, exist_ok=True)
    frame.to_latex(node.outputs[0].with_suffix(".tex"), index=False)
    _render(node, units, table=text.markdown_table(frame))
    _record(node, nodes)
    print(f"{node.id}: done")


def run(target: str) -> None:
    """Bring `target` up to date."""
    nodes = dag.load()
    for node in dag.upstream(nodes, target):
        if node.type == "generate" or (node.type == "preprocess" and node.id != target):
            continue  # never run as a dependency; a unit reports what it misses
        else:
            handler = {"preprocess": _preprocess, "unit": _unit}
            handler.update(figure=_figure, table=_table)
            handler[node.type](node, nodes)
            if node.type == "preprocess":
                print(f"{node.id}: done")


def run_all() -> None:
    """Every unit, figure and table; each unit once."""
    nodes = dag.load()
    for node in sorted(nodes.values(), key=lambda n: (dag.TYPES.index(n.type), n.id)):
        if node.type == "unit":
            _unit(node, nodes)
        elif node.type in ("figure", "table"):
            {"figure": _figure, "table": _table}[node.type](node, nodes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("targets", nargs="+", help="node ids, 'all' or 'dag'")
    for target in parser.parse_args().targets:
        if target == "dag":
            dag.write()
        elif target == "all":
            run_all()
        else:
            run(target)


if __name__ == "__main__":
    main()
