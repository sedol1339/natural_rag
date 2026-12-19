"""Render a saved HippoRAG graph as an SVG using Graphviz sfdp."""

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
    names = {}
    for vertex in graph.vs:
        content = vertex["content"]
        if vertex["name"].startswith("chunk-"):
            first_line = content.split("\n", 1)[0].strip().removeprefix("Title: ")
            content = f"[chunk] {first_line[:120] or vertex['name']}"
        names[vertex.index] = content
    edges = ((edge.source, edge.target, f"weight={edge['weight']:.6g}") for edge in graph.es)
    return describe_graph(names, edges, label_count, directed=graph.is_directed(), graph_name="hipporag")


def main() -> None:
    parser = render_argument_parser(__doc__)
    args = parse_render_args(parser)
    try:
        paths = sorted((args.index_dir / "storage").rglob("graph.pickle"))
        if len(paths) != 1:
            raise ValueError(f"Expected one graph.pickle in {args.index_dir / 'storage'}, found {len(paths)}.")
        graph = ig.Graph.Read_Pickle(str(paths[0]))
        dot, nodes, edges = graph_description(graph, args.labels)
        render_svg(dot, args.output)
    except (OSError, EOFError, ValueError, KeyError, ig.InternalError, pickle.UnpicklingError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    pair_type = "directed" if graph.is_directed() else "undirected"
    print(f"{args.output}: {nodes:,} nodes, {edges:,} {pair_type} pairs, {graph.ecount():,} edges")


if __name__ == "__main__":
    main()
