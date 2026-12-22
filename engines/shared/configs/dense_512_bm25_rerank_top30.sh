source engines/shared/run.sh || return
CONFIG_NAME=dense_512_bm25_rerank_top30
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
Dense retrieval (gte-multilingual-base, cosine similarity) and BM25 each retrieve 100 chunks (512-token chunks, 64-token overlap). Reciprocal rank fusion (RRF, k=60) combines the rankings. Qwen3-Reranker-0.6B reranks the top 100 candidates and selects 30 for the context.'
USE_INDEX=(dense_512:/index bm25:/bm25)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --rerank-candidates 100 --top-k 30 --rerank-model Qwen3-Reranker-0.6B
}
