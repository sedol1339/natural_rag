source engines/shared/run.sh || return
CONFIG_NAME=dense_512_rerank
USE_INDEX=(dense_512:/index)

run_rest_api() {
  run_retrieval dense 512 --rerank-model Qwen3-Reranker-0.6B
}
