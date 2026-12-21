"""Fuse dense and lexical rankings over the same chunk positions."""

import sqlite3

from natural_rag_evals.rest_api_rag.bm25 import search_passages
from natural_rag_evals.rest_api_rag.passages import RERANK_CANDIDATES


RRF_K = 60


def open_bm25(root, dense):
    from natural_rag_evals.rest_api_rag.sources import compatible_manifest

    manifest = compatible_manifest(root, dense)
    for key in ("chunk_size", "chunk_overlap", "tokenizer"):
        if manifest["build_settings"][key] != dense["build_settings"][key]:
            raise ValueError(f"Incompatible BM25 and dense indexes: {key}")
    return open_bm25_database(root / "passages.sqlite3")


def open_bm25_database(path):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)


def retrieve(retriever, index, question, top_k, *, bm25=None, rerank=None, rerank_candidates=RERANK_CANDIDATES):
    depth = max(rerank_candidates, top_k) if rerank else top_k
    if bm25 is not None:
        matches = hybrid_search(bm25, retriever, index, question, depth)
    else:
        matches = retriever.search(index, question, depth)
    return rerank(question, matches, top_k) if rerank else matches


def hybrid_search(db, retriever, index, question, top_k):
    candidates = {}
    dense = retriever.search(index, question, top_k, include_chunk_index=True)
    for rank, match in enumerate(dense, start=1):
        chunk_index = match["chunk_index"]
        candidates[chunk_index] = {
            **index.chunks[chunk_index],
            "dense_score": match["score"],
            "score": 1 / (RRF_K + rank),
        }
    lexical = search_passages(db, question, top_k)
    for rank, (chunk_index, _, _, _, score) in enumerate(lexical, start=1):
        if chunk_index not in candidates:
            candidates[chunk_index] = {**index.chunks[chunk_index], "score": 0.0}
        candidates[chunk_index]["bm25_score"] = score
        candidates[chunk_index]["score"] += 1 / (RRF_K + rank)
    return sorted(candidates.values(), key=lambda match: match["score"], reverse=True)[:top_k]
