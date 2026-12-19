"""Render a saved RAGU knowledge graph as an SVG using Graphviz sfdp."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from natural_rag_evals.graph_rag_utils.render_graph import (
    graph_description as describe_graph,
    parse_render_args,
    render_argument_parser,
    render_svg,
)


def graph_description(graph: nx.MultiDiGraph, label_count: int) -> tuple[str, int, int]:
    if not graph.is_directed():
        raise ValueError("Expected a directed RAGU knowledge graph.")
    names = {node: data["entity_name"] for node, data in graph.nodes(data=True)}
    edges = ((source, target, data["relation_type"]) for source, target, data in graph.edges(data=True))
    return describe_graph(names, edges, label_count, directed=True, graph_name="ragu")


def main() -> None:
    parser = render_argument_parser(__doc__)
    args = parse_render_args(parser)
    try:
        graph = nx.read_gml(args.index_dir / "storage" / "knowledge_graph.gml")
        dot, nodes, edges = graph_description(graph, args.labels)
        render_svg(dot, args.output)
    except (OSError, ValueError, KeyError, nx.NetworkXException, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{args.output}: {nodes:,} entities, {edges:,} directed pairs, {graph.number_of_edges():,} relations")


if __name__ == "__main__":
    main()
