source "${BASH_SOURCE[0]%/*}/dense_512.sh" || return
CONFIG_NAME=dense_512_bm25_rerank_llms

run_rest_api() {
  run_dense 512 Qwen3-Reranker-0.6B --guide --bm25-rrf
}
