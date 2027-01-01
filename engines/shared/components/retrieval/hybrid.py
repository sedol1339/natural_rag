"""Fuse dense and lexical rankings over the same chunk positions."""

from components.retrieval.bm25 import search_passages


RRF_K = 60
RERANK_CANDIDATES = 30


def retrieve(retriever, index, question, top_k, *, bm25=None, rerank=None,
             rerank_candidates=RERANK_CANDIDATES, bm25_supplement=0):
    if bm25_supplement:
        return supplemented_search(bm25, retriever, index, question, top_k, bm25_supplement)
    depth = max(rerank_candidates, top_k) if rerank else top_k
    if bm25 is not None:
        matches = hybrid_search(bm25, retriever, index, question, depth)
    else:
        matches = retriever.search(index, question, depth)
    return rerank(question, matches, top_k) if rerank else matches


def hybrid_search(db, retriever, index, question, top_k, *, include_chunk_index=False):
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
    ranked = sorted(candidates.items(), key=lambda item: item[1]["score"], reverse=True)[:top_k]
    if include_chunk_index:
        return [dict(match, chunk_index=row) for row, match in ranked]
    return [match for _, match in ranked]

def supplemented_search(db, retriever, index, question, top_k, bm25_limit):
    bm25_limit = min(bm25_limit, top_k - 1)
    if not bm25_limit:
        return retriever.search(index, question, top_k)

    dense = retriever.search(index, question, top_k, include_chunk_index=True)
    prefix = top_k - bm25_limit
    ranked = [(match.pop("chunk_index"), match) for match in dense]
    selected = dict(ranked[:prefix])
    # The first top_k lexical hits contain at least bm25_limit new rows if
    # that many hits exist beyond the dense prefix.
    for chunk_index, _, _, _, score in search_passages(db, question, top_k):
        if chunk_index not in selected:
            selected[chunk_index] = {**index.chunks[chunk_index], "score": score, "bm25_score": score}
            bm25_limit -= 1
            if not bm25_limit:
                break
    for chunk_index, match in ranked[prefix:]:
        selected.setdefault(chunk_index, match)
    return list(selected.values())[:top_k]
