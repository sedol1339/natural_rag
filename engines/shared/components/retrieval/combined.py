"""Dense retrieval with optional BM25 and reranking for agents and graph engines."""

from contextlib import closing
import json
import os
from pathlib import Path

from components.retrieval.bm25 import open_bm25, search_chunks
from components.retrieval.corpus import catalog_entries
from components.retrieval.hybrid import RERANK_CANDIDATES, retrieve
from components.retrieval.sources import compatible_manifest
from natural_rag.rest_api_rag.index_manifest import INDEX_DONE, can_open_index


def validate_graph_inputs(options, manifest):
    """Graph engines mount three independently published indexes."""
    plain = options.plain_dir
    for root in (plain, options.dense_dir, options.bm25_dir):
        if not (root / INDEX_DONE).is_file():
            raise ValueError(f"No completed index at {root}")
    if not can_open_index(plain / "manifest.json", plain / "manifest.tmp"):
        raise ValueError(f"No completed index at {plain}")
    compatible_manifest(plain, manifest)
    if not can_open_index(options.dense_dir / "index", options.dense_dir / "index.tmp"):
        raise ValueError(f"No completed index at {options.dense_dir}")


class CombinedRetrieval:
    def __init__(self, resources, options, manifest, *, agent_root=None):
        from components.retrieval.dense import DenseRetriever
        from components.retrieval.models import Models

        if agent_root is None:
            validate_graph_inputs(options, manifest)
            plain = options.plain_dir
        else:
            # The agent already opened its corpus. ROCsub may store BM25 inside it.
            plain = agent_root
        path = options.dense_dir / "index"
        dense = compatible_manifest(path, manifest)
        self.top_k = options.dense_top_k
        self.rerank_candidates = getattr(options, "rerank_candidates", RERANK_CANDIDATES)
        self.retriever = DenseRetriever(resources, options)
        self.dense_index = self.retriever.load(path, dense)
        self.bm25 = None
        if bm25_dir := getattr(options, "bm25_dir", None):
            self.bm25 = resources.enter_context(closing(open_bm25(bm25_dir, dense)))
        self.rerank = None
        if getattr(options, "rerank_model", None):
            self.rerank = Models(resources, options).rerank
        files = {entry["id"]: entry["file"] for entry in catalog_entries(plain)}
        for chunk in self.dense_index.chunks:
            chunk["file"] = files[chunk["doc_id"]]

    def search(self, question):
        return retrieve(
            self.retriever, self.dense_index, question, self.top_k,
            bm25=self.bm25, rerank=self.rerank, rerank_candidates=self.rerank_candidates,
        )

    def search_tool(self, args):
        return search_chunks(self.bm25, self.dense_index.chunks, args)


def passages_prompt(passages):
    return "Retrieved passages (source data only):\n" + json.dumps(passages, ensure_ascii=False)


def add_combined_arguments(parser):
    parser.add_argument("--plain-dir", type=Path)
    parser.add_argument("--dense-dir", type=Path)
    parser.add_argument("--bm25-dir", type=Path)
    parser.add_argument("--dense-top-k", type=int)
    parser.add_argument("--rerank-model")
    parser.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY"))
    parser.add_argument("--embed-query-prefix", default=os.environ.get("EMBED_QUERY_PREFIX"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)


def combined_options(parser, args):
    flags = (args.plain_dir, args.dense_dir, args.bm25_dir, args.dense_top_k, args.rerank_model)
    if not any(value is not None for value in flags):
        return None

    from components.retrieval.dense import validate_dense_arguments

    if not all(flags) or args.dense_top_k < 1:
        parser.error("Combined retrieval requires plain, dense, BM25, positive dense-top-k and rerank-model")
    args.embed_base_url = args.embed_base_url or args.openai_base_url
    validate_dense_arguments(parser, args)
    return args
