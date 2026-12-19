"""Render a saved FastGraphRAG knowledge graph as an SVG using Graphviz sfdp."""

from __future__ import annotations

from pathlib import Path
import pickle
import subprocess
import sys

import igraph as ig

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from natural_rag_evals.graph_rag_utils.render_graph import (
    graph_description as describe_graph,
    parse_render_args,
    render_argument_parser,
    render_svg,
)


def graph_description(graph: ig.Graph, label_count: int) -> tuple[str, int, int]:
    names = {vertex.index: vertex["name"] for vertex in graph.vs}
    edges = ((edge.source, edge.target, edge["description"]) for edge in graph.es)
    return describe_graph(names, edges, label_count, directed=graph.is_directed(), graph_name="fast_graphrag")


def main() -> None:
    parser = render_argument_parser(__doc__)
    args = parse_render_args(parser)
    try:
        graph = ig.Graph.Read_Picklez(str(args.index_dir / "storage" / "graph_igraph_data.pklz"))
        dot, nodes, edges = graph_description(graph, args.labels)
        render_svg(dot, args.output)
    except (OSError, EOFError, ValueError, KeyError, ig.InternalError, pickle.UnpicklingError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    pair_type = "directed" if graph.is_directed() else "undirected"
    print(f"{args.output}: {nodes:,} entities, {edges:,} {pair_type} pairs, {graph.ecount():,} relations")


if __name__ == "__main__":
    main()
