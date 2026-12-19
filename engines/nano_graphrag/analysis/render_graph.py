"""Render a saved NanoGraphRAG knowledge graph as an SVG using Graphviz sfdp."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from xml.etree.ElementTree import ParseError

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from natural_rag_evals.graph_rag_utils.render_graph import (
    graph_description as describe_graph,
    parse_render_args,
    render_argument_parser,
    render_svg,
)


def graph_description(graph: nx.Graph, label_count: int) -> tuple[str, int, int]:
    names = {node: node.strip('"') for node in graph.nodes}
    edges = (
        (source, target, data.get("description", ""))
        for source, target, data in graph.edges(data=True)
    )
    return describe_graph(names, edges, label_count, directed=graph.is_directed(), graph_name="nano_graphrag")


def main() -> None:
    parser = render_argument_parser(__doc__)
    args = parse_render_args(parser)
    try:
        graph = nx.read_graphml(args.index_dir / "storage" / "graph_chunk_entity_relation.graphml")
        dot, nodes, edges = graph_description(graph, args.labels)
        render_svg(dot, args.output)
    except (OSError, ValueError, KeyError, ParseError, nx.NetworkXException, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    pair_type = "directed" if graph.is_directed() else "undirected"
    print(f"{args.output}: {nodes:,} entities, {edges:,} {pair_type} pairs, {graph.number_of_edges():,} relations")


if __name__ == "__main__":
    main()
