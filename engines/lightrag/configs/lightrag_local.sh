CONFIG_NAME=lightrag_local
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers using LightRAG local search, which starts from matching entities and retrieves their relationships and source chunks.'
USE_INDEX=(lightrag_hybrid:/index)

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --query-mode local --structured-extraction \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" --no-llm-cache
}
