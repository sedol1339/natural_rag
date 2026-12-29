"""Fuse dense and lexical rankings over the same chunk positions."""

from components.retrieval.bm25 import search_passages


RRF_K = 60
RERANK_CANDIDATES = 30


def retrieve(
    retriever, index, question, top_k, *, bm25=None, rerank=None,
    rerank_candidates=RERANK_CANDIDATES, rrf_candidates=None,
):
    depth = max(rerank_candidates, top_k) if rerank else top_k
    if bm25 is not None:
        matches = hybrid_search(bm25, retriever, index, question, depth, candidate_depth=rrf_candidates)
    else:
        matches = retriever.search(index, question, depth)
    return rerank(question, matches, top_k) if rerank else matches


def hybrid_search(db, retriever, index, question, top_k, *, candidate_depth=None):
    depth = max(candidate_depth or top_k, top_k)
    candidates = {}
    dense = retriever.search(index, question, depth, include_chunk_index=True)
    for rank, match in enumerate(dense, start=1):
        chunk_index = match["chunk_index"]
        candidates[chunk_index] = {
            **index.chunks[chunk_index],
            "dense_score": match["score"],
            "score": 1 / (RRF_K + rank),
        }
    lexical = search_passages(db, question, depth)
    for rank, (chunk_index, _, _, _, score) in enumerate(lexical, start=1):
        if chunk_index not in candidates:
            candidates[chunk_index] = {**index.chunks[chunk_index], "score": 0.0}
        candidates[chunk_index]["bm25_score"] = score
        candidates[chunk_index]["score"] += 1 / (RRF_K + rank)
    return sorted(candidates.values(), key=lambda match: match["score"], reverse=True)[:top_k]
