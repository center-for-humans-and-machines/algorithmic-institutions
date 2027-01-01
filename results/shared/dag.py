"""The pipeline as data: every node's `node.yml`, collected into one graph."""

from __future__ import annotations

import json
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Optional

import yaml

from . import paths

TYPES = (
    "generate",
    "preprocess",
    "unit",
    "figure",
    "table",
)  # edges only go down this list
FOLDER = {
    "generate": "generate",
    "preprocess": "preprocess",
    "units": "unit",
    "figures": "figure",
    "tables": "table",
}


@dataclass(frozen=True)
class Node:
    id: str
    type: str
    strand: Optional[str]  # None for figures and tables, where strands meet
    dir: Path
    spec: dict

    @property
    def inputs(self) -> list:
        return self.spec.get("inputs", [])

    @property
    def outputs(self) -> list:
        """Data nodes write under the strand's data folder, the others by their code."""
        if self.spec.get("in_repo"):
            root = paths.REPO_ROOT  # a source kept elsewhere in this repository
        elif self.spec.get("committed"):
            root = self.dir
        elif self.type in ("generate", "preprocess"):
            root = paths.data_dir() / self.strand
        else:
            root = paths.output_dir(self.dir)
        return [root / output for output in self.spec["outputs"]]


def _node(file: Path) -> Node:
    spec = yaml.safe_load(file.read_text())
    folder = file.parent
    parts = folder.relative_to(paths.RESULTS_DIR).parts
    in_strand = parts[0] == "strands"
    node_id = "/".join(parts[1:] if in_strand else parts)
    if spec["type"] != FOLDER[parts[-2]]:
        raise ValueError(f"{node_id}: type {spec['type']} in a {parts[-2]}/ folder")
    return Node(node_id, spec["type"], parts[1] if in_strand else None, folder, spec)


def check(nodes: dict) -> None:
    """Inputs exist, edges go down the types, strands meet in figures and tables."""
    for node in nodes.values():
        for source in (nodes[i] for i in node.inputs):
            if TYPES.index(source.type) >= TYPES.index(node.type):
                raise ValueError(
                    f"{node.id}: a {node.type} cannot read "
                    f"the {source.type} {source.id}"
                )
            if node.strand and source.strand != node.strand:
                raise ValueError(f"{node.id}: reads {source.id} from another strand")
            if not node.strand and source.type != "unit":
                raise ValueError(
                    f"{node.id}: a {node.type} reads units only, not {source.id}"
                )
        if "supports" in node.spec and node.spec["supports"] not in nodes:
            raise ValueError(f"{node.id}: supports unknown {node.spec['supports']}")


def load() -> dict:
    """All nodes by id: strands, figures and tables."""
    patterns = ("strands/*/*/*", "figures/*", "tables/*")
    folders = [f for p in patterns for f in sorted(paths.RESULTS_DIR.glob(p))]
    files = [f / "node.yml" for f in folders if (f / "node.yml").exists()]
    nodes = {n.id: n for n in map(_node, files)}
    check(nodes)
    return nodes


def upstream(nodes: dict, target: str) -> list:
    """The target and everything it depends on, in the order it has to exist."""
    graph, todo = {}, [target]
    while todo:
        node = nodes[todo.pop()]
        graph[node.id] = node.inputs
        todo += node.inputs
    return [nodes[i] for i in TopologicalSorter(graph).static_order()]


def as_json(nodes: dict) -> dict:
    """Nodes and edges, enough to draw the pipeline without reading any code."""
    listed = [
        {
            "id": node.id,
            "type": node.type,
            "strand": node.strand,
            "path": str(node.dir.relative_to(paths.REPO_ROOT)),
            **{
                k: v
                for k, v in node.spec.items()
                if k not in ("type", "strand", "params")
            },
        }
        for node in sorted(nodes.values(), key=lambda n: (TYPES.index(n.type), n.id))
    ]
    edges = [
        {"from": source, "to": n["id"]}
        for n in listed
        for source in n.get("inputs", [])
    ]
    data = {"local": "results/data", "layout": "<strand>/<output>"}
    return {"data": data, "nodes": listed, "edges": edges}


def write() -> None:
    paths.DAG_JSON.write_text(json.dumps(as_json(load()), indent=1) + "\n")
