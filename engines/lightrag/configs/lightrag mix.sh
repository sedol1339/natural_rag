CONFIG_NAME='lightrag mix'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: LightRAG builds the graph.
Inference: LightRAG mix mode combines hybrid graph search with vector search over chunks.'
USE_INDEX=('lightrag hybrid:/index')

run_rest_api() {
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_llm "$INFERENCE_LLM" || return
  serve_models vllm "$EMBEDDER-FP16" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$INFERENCE_LLM" --embed-model "$EMBEDDER" --embedding-dim 768 \
    --query-mode mix --structured-extraction \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" --no-llm-cache
}
