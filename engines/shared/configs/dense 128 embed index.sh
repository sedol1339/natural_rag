source engines/shared/run.sh || return
CONFIG_NAME='dense 128 embed index'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=0
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: Build a dense index with the selected embedder over 128-token chunks with 64-token overlap.'
INDEX_ONLY=1

run_rest_api() {
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  serve_models vllm "$EMBEDDER-FP16" || return
  start_engine --adapter dense --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$EMBEDDER" --chunk-size 128
}
