source "${BASH_SOURCE[0]%/*}/dense_512.sh" || return
CONFIG_NAME=dense_512_bm25_rerank_top30

run_rest_api() {
  run_dense 512 Qwen3-Reranker-0.6B --bm25-rrf --rerank-candidates 100 --top-k 30
}
