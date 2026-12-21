"""Open the three shared indexes used for combined retrieval in graph engines."""

from contextlib import closing
from functools import partial
import json
import os
from pathlib import Path

from natural_rag_evals.rest_api_rag.index_manifest import INDEX_DONE, can_open_index


class CombinedRetrieval:
    def __init__(self, resources, options, manifest):
        from openai import OpenAI
        from components.retrieval.dense import DenseIndex, DenseRetriever
        from components.retrieval.hybrid import open_bm25
        from components.retrieval.passages import rerank_passages
        from components.retrieval.sources import compatible_manifest

        plain = options.plain_dir
        if not (plain / INDEX_DONE).is_file() or not can_open_index(plain / "manifest.json", plain / "manifest.tmp"):
            raise ValueError(f"No completed index at {plain}")
        compatible_manifest(plain, manifest)
        for root in (options.dense_dir, options.bm25_dir):
            if not (root / INDEX_DONE).is_file():
                raise ValueError(f"No completed index at {root}")
        path = options.dense_dir / "index"
        if not can_open_index(path, options.dense_dir / "index.tmp"):
            raise ValueError(f"No completed index at {options.dense_dir}")
        dense = compatible_manifest(path, manifest)
        self.top_k = options.dense_top_k
        self.retriever = DenseRetriever(resources, options)
        if any(dense["build_settings"][key] != value
               for key, value in self.retriever.build_settings.items() if key != "embed_base_url"):
            raise ValueError("Incompatible dense settings")
        self.dense_index = DenseIndex.load(path, dense)
        self.bm25 = resources.enter_context(closing(open_bm25(options.bm25_dir, dense)))
        client = resources.enter_context(
            OpenAI(base_url=options.openai_base_url, api_key=options.openai_api_key)
        )
        self.rerank = partial(rerank_passages, client, options.rerank_model)
        files = {}
        with (options.plain_dir / "catalog.jsonl").open(encoding="utf-8") as catalog:
            for line in catalog:
                entry = json.loads(line)
                files[entry["id"]] = entry["file"]
        for chunk in self.dense_index.chunks:
            chunk["file"] = files[chunk["doc_id"]]

    def search(self, question):
        from components.retrieval.hybrid import retrieve

        return retrieve(
            self.retriever, self.dense_index, question, self.top_k,
            bm25=self.bm25, rerank=self.rerank,
        )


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
