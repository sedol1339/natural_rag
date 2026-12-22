"""Render knowledge graphs as SVG using Graphviz sfdp."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import TypeVar


NodeId = TypeVar("NodeId", int, str)


def graph_description(
    names: dict[NodeId, str],
    edges: Iterable[tuple[NodeId, NodeId, str]],
    label_count: int,
    *,
    directed: bool,
    graph_name: str,
) -> tuple[str, int, int]:
    if not names:
        raise ValueError("The knowledge graph is empty.")

    neighbors = defaultdict(set)
    relations = defaultdict(Counter)
    for source, target, label in edges:
        neighbors[source].add(target)
        neighbors[target].add(source)
        if not directed and source > target:
            source, target = target, source
        relations[source, target][label] += 1

    entities = sorted(names, key=lambda node: (-len(neighbors[node]), names[node], node))
    node_ids = {node: index for index, node in enumerate(entities)}

    def quote(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    graph_type = "digraph" if directed else "graph"
    connector = "->" if directed else "--"
    tooltip_connector = "→" if directed else "—"
    lines = [
        f"{graph_type} {graph_name} {{",
        'graph [start=42, overlap=prism, outputorder=edgesfirst, splines=line, bgcolor="#ffffff"];',
        'node [shape=circle, fixedsize=true, style=filled, color="#ffffff", fillcolor="#286b85",'
        ' fontname="sans-serif", fontsize=9, fontcolor="#172e42"];',
        'edge [color="#4d7084c0", arrowsize=0.44, penwidth=1.0];',
    ]
    for node in entities:
        index = node_ids[node]
        name = names[node]
        size = min(0.55, 0.075 + 0.035 * math.sqrt(len(neighbors[node])))
        label = f", xlabel={quote(name)}" if index < label_count else ""
        lines.append(f'{index} [label="", width={size:.3f}, tooltip={quote(name)}{label}];')
    for (source, target), labels in sorted(relations.items()):
        predicates = ", ".join(
            f"{label} (×{count})" if count > 1 else label for label, count in sorted(labels.items())
        )
        tooltip = quote(f"{names[source]} {tooltip_connector} {names[target]}: {predicates}")
        lines.append(f"{node_ids[source]} {connector} {node_ids[target]} [tooltip={tooltip}];")
    lines.append("}")
    return "\n".join(lines), len(entities), len(relations)


def render_argument_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--index-dir", type=Path, required=True, help="Directory with manifest.json")
    parser.add_argument("--output", type=Path, help="SVG path (default: graph.svg next to index/)")
    parser.add_argument("--labels", type=int, default=30, help="Number of high-degree nodes to label")
    return parser


def parse_render_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if args.labels < 0:
        parser.error("--labels must be nonnegative")

    args.index_dir = args.index_dir.expanduser().resolve()
    args.output = args.output or args.index_dir.parent / "graph.svg"
    return args


def render_svg(dot: str, output: Path) -> None:
    if shutil.which("sfdp") is None:
        raise ValueError("Graphviz sfdp is required to render the graph.")
    svg = subprocess.run(
        ["sfdp", "-Tsvg"], input=dot.encode(), stdout=subprocess.PIPE, check=True,
    ).stdout
    output.write_bytes(svg)
