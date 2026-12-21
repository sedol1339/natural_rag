"""Search or read a saved LightRAG graph and print JSON to stdout."""

import argparse
import json
import os
from pathlib import Path
from xml.etree.ElementTree import ParseError

import networkx as nx
from openai import OpenAI, OpenAIError

from natural_rag_evals.graph_agent_tools import (
    DEFAULT_TEXT_TOP_N, DEFAULT_TOP_N, READ_CHUNKS_TOOL, READ_EDGE_TOOL, READ_NODE_TOOL, TEXT_SEARCH_TOOL,
    LightRAGSearch, TOOL_DESCRIPTIONS,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL"),
                        help="OpenAI-compatible embedding URL including /v1 (or EMBED_BASE_URL)")
    parser.add_argument("--embed-model", help="Embedding model, defaults to the index manifest")
    parser.add_argument("--embedding-dim", type=int,
                        help="Vector dimension, defaults to the index manifest")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("local", "global"):
        subparser = commands.add_parser(command, help=TOOL_DESCRIPTIONS[f"graph_{command}"])
        subparser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N,
                               help=f"Maximum number of hits (default {DEFAULT_TOP_N})")
        subparser.add_argument("terms", nargs="+", help="Search terms, quote each multiword term")
    read_node = commands.add_parser("read-node", help=TOOL_DESCRIPTIONS[READ_NODE_TOOL])
    read_node.add_argument("entity_names", nargs="+", help="Exact names of entities, quote multiword names")
    read_edge = commands.add_parser("read-edge", help=TOOL_DESCRIPTIONS[READ_EDGE_TOOL])
    read_edge.add_argument("source", help="Exact name of one endpoint")
    read_edge.add_argument("target", help="Exact name of the other endpoint")
    read_chunks = commands.add_parser("read-node-chunks", help=TOOL_DESCRIPTIONS[READ_CHUNKS_TOOL])
    read_chunks.add_argument("entity_name", help="Exact name of the entity, quote multiword names")
    text_search = commands.add_parser("text-search", help=TOOL_DESCRIPTIONS[TEXT_SEARCH_TOOL])
    text_search.add_argument("--top-n", type=int, default=DEFAULT_TEXT_TOP_N,
                             help=f"Maximum number of hits (default {DEFAULT_TEXT_TOP_N})")
    text_search.add_argument("query", help="Literal text to find, quote multiword phrases")
    args = parser.parse_args()
    if args.command in ("local", "global") and not args.embed_base_url:
        parser.error("set --embed-base-url or EMBED_BASE_URL")

    try:
        if args.command == "text-search":
            result = LightRAGSearch(args.index_dir).call_tool(
                TEXT_SEARCH_TOOL, query=args.query, top_n=args.top_n,
            )
        elif args.command == "read-node-chunks":
            result = LightRAGSearch(args.index_dir).call_tool(READ_CHUNKS_TOOL, entity_name=args.entity_name)
        elif args.command == "read-edge":
            result = LightRAGSearch(args.index_dir).call_tool(READ_EDGE_TOOL, source=args.source, target=args.target)
        elif args.command == "read-node":
            search = LightRAGSearch(args.index_dir)
            if len(args.entity_names) == 1:
                result = search.call_tool(READ_NODE_TOOL, entity_name=args.entity_names[0])
            else:
                result = search.call_tool(READ_NODE_TOOL, entity_names=args.entity_names)
        else:
            with OpenAI(
                base_url=args.embed_base_url,
                api_key=os.environ.get("EMBED_API_KEY") or "local",
                timeout=30,
            ) as embedder:
                search = LightRAGSearch(
                    args.index_dir, embedder, embed_model=args.embed_model, embedding_dim=args.embedding_dim,
                )
                result = search.call_tool(f"graph_{args.command}", terms=args.terms, top_n=args.top_n)
    except (OSError, ValueError, KeyError, AssertionError, OpenAIError, ParseError, nx.NetworkXException) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
