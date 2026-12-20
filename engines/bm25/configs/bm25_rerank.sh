source "${BASH_SOURCE[0]%/*}/bm25.sh" || return
CONFIG_NAME=bm25_rerank
USE_INDEX=bm25

run_rest_api() {
  run_bm25 Qwen3-Reranker-0.6B
}
