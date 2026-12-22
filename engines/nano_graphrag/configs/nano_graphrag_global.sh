CONFIG_NAME=nano_graphrag_global
CONFIG_DESCRIPTION='In global mode, NanoGraphRAG groups graph community summaries into batches. Qwen3.6-35B-A3B answers the question for each batch and combines the results (map-reduce).'
USE_INDEX=(nano_graphrag:/index)

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${NANO_GRAPHRAG_IMAGE:-natural-rag-nano-graphrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --query-mode global --no-llm-cache \
    --vllm-embedding-truncation \
    --structured-community-reports
}
