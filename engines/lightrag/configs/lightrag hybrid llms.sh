CONFIG_NAME='lightrag hybrid llms'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing:
- A single Bash session generates llms.txt.
- LightRAG builds the graph.
Inference: LightRAG hybrid search combines local search over entities with global search over relationships. The context includes llms.txt.'
USE_INDEX=('lightrag hybrid:/index' llms:/llms)

run_rest_api() {
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_llm "$INFERENCE_LLM" || return
  serve_models vllm "$EMBEDDER-FP16" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$INFERENCE_LLM" --embed-model "$EMBEDDER" --embedding-dim 768 \
    --query-mode hybrid --structured-extraction \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" \
    --guide-dir /llms --no-llm-cache
}
