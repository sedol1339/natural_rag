CONFIG_NAME=nano_graphrag

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${NANO_GRAPHRAG_IMAGE:-natural-rag-nano-graphrag}" || return
  serve_models "$llm" "$embedder" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --structured-community-reports
}
