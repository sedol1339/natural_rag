source engines/shared/run.sh || return
CONFIG_NAME=bm25_rerank
USE_INDEX=(bm25:/index)

run_rest_api() {
  run_retrieval bm25 512 --rerank-model Qwen3-Reranker-0.6B
}
