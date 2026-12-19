CONFIG_NAME=hierarchical

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${HIERARCHICAL_IMAGE:-natural-rag-hierarchical}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return

  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$embedder" \
    --llm-model "$llm" --answer-model "$llm" \
    --max-completion-tokens 16384
}
