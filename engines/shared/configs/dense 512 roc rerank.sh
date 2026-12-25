source engines/shared/run.sh || return
CONFIG_NAME='dense 512 roc rerank'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Indexing: The heavy indexing model generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions. Both original documents and summaries are indexed in the vector index.
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 30 chunks. The reranker selects the top 10.'
USE_INDEX=(plain:/index roc:/roc)
REPLACE_INDEX=1

run_rest_api() {
  local args=()
  if [[ $INDEX_MODE == replace ]]; then
    args=(--plain-dir /index --roc-dir /roc)
  fi
  run_retrieval dense 512 --rerank-model "$RERANKER" "${args[@]}"
}
