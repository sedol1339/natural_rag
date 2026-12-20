source engines/shared/run.sh || return
CONFIG_NAME=dense_512_bm25_rerank_top30
USE_INDEX=(dense_512:/index bm25:/bm25)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --rerank-candidates 100 --top-k 30 --rerank-model Qwen3-Reranker-0.6B
}
