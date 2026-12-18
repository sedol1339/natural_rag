"""Render a saved RAGU knowledge graph as an SVG using Graphviz sfdp."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil
import subprocess

import networkx as nx


def graph_description(graph: nx.MultiDiGraph, label_count: int) -> tuple[str, int, int]:
    if not graph.is_directed():
        raise ValueError("Expected a directed RAGU knowledge graph.")
    if not graph.number_of_nodes():
        raise ValueError("The knowledge graph is empty.")

    names = {node: data["entity_name"] for node, data in graph.nodes(data=True)}
    degrees = {
        node: len(set(graph.predecessors(node)) | set(graph.successors(node)))
        for node in graph
    }
    entities = sorted(graph, key=lambda node: (-degrees[node], names[node], node))
    node_ids = {node: index for index, node in enumerate(entities)}
    relations = defaultdict(Counter)
    for source, target, data in graph.edges(data=True):
        relations[source, target][data["relation_type"]] += 1

    def quote(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = [
        "digraph ragu {",
        'graph [start=42, overlap=prism, outputorder=edgesfirst, splines=line, bgcolor="#ffffff"];',
        'node [shape=circle, fixedsize=true, style=filled, color="#ffffff", fillcolor="#286b85",'
        ' fontname="sans-serif", fontsize=9, fontcolor="#172e42"];',
        'edge [color="#63859760", arrowsize=0.36, penwidth=0.65];',
    ]
    for node in entities:
        index = node_ids[node]
        name = names[node]
        size = min(0.55, 0.075 + 0.035 * math.sqrt(degrees[node]))
        label = f", xlabel={quote(name)}" if index < label_count else ""
        lines.append(f'{index} [label="", width={size:.3f}, tooltip={quote(name)}{label}];')
    for (source, target), labels in sorted(relations.items()):
        predicates = ", ".join(
            f"{label} (×{count})" if count > 1 else label for label, count in sorted(labels.items())
        )
        tooltip = quote(f"{names[source]} → {names[target]}: {predicates}")
        lines.append(f"{node_ids[source]} -> {node_ids[target]} [tooltip={tooltip}];")
    lines.append("}")
    return "\n".join(lines), len(entities), len(relations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True, help="Directory with manifest.json")
    parser.add_argument("--output", type=Path, help="SVG path (default: graph.svg next to index/)")
    parser.add_argument("--labels", type=int, default=30, help="Number of high-degree nodes to label")
    args = parser.parse_args()
    if args.labels < 0:
        parser.error("--labels must be nonnegative")

    index_dir = args.index_dir.expanduser().resolve()
    output = args.output or index_dir.parent / "graph.svg"
    try:
        if shutil.which("sfdp") is None:
            raise ValueError("Graphviz sfdp is required to render the graph.")
        graph = nx.read_gml(index_dir / "storage" / "knowledge_graph.gml")
        dot, nodes, edges = graph_description(graph, args.labels)
        svg = subprocess.run(["sfdp", "-Tsvg"], input=dot.encode(), stdout=subprocess.PIPE,
                             check=True).stdout
        output.write_bytes(svg)
    except (OSError, ValueError, KeyError, nx.NetworkXException, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{output}: {nodes:,} entities, {edges:,} directed pairs, {graph.number_of_edges():,} relations")


if __name__ == "__main__":
    main()
