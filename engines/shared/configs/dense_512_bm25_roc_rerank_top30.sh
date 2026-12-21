source engines/shared/run.sh || return
CONFIG_NAME=dense_512_bm25_roc_rerank_top30
USE_INDEX=(plain:/index roc:/roc)
REPLACE_INDEX=1

run_rest_api() {
  local args=()
  if [[ $INDEX_MODE == replace ]]; then
    args=(--plain-dir /index --roc-dir /roc)
  fi
  run_retrieval dense 512 --build-bm25 --rerank-candidates 100 --top-k 30 --rerank-model Qwen3-Reranker-0.6B "${args[@]}"
}
