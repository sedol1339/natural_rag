"""Fuse dense and lexical rankings over the same chunk positions."""

import sqlite3

from natural_rag_evals.rest_api_rag.bm25 import index_passages, search_passages


RRF_K = 60


def build_bm25(chunks):
    # EngineServer handles requests serially, even when served on another thread.
    db = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        index_passages(db, chunks)
    except BaseException:
        db.close()
        raise
    return db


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
