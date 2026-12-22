source engines/shared/run.sh || return
CONFIG_NAME=bm25_rerank
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
BM25 selects 30 chunks by matching terms from the question against titles and chunk text (SQLite FTS5, 512-token chunks, 64-token overlap). Qwen3-Reranker-0.6B reranks them and selects the top 10 for the context.'
USE_INDEX=(bm25:/index)

run_rest_api() {
  run_retrieval bm25 512 --rerank-model Qwen3-Reranker-0.6B
}
