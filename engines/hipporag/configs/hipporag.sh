CONFIG_NAME=hipporag

run_rest_api() {
  local llm=Qwen3.6-35B-A3B
  # HippoRAG selects its OpenAI embedding client by the text-embedding prefix.
  local embed_alias=text-embedding-gte-multilingual-base
  prepare_rest_api "${HIPPORAG_IMAGE:-natural-rag-hipporag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 --alias "$embed_alias" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --vllm-embedding-truncation \
    --qa-prompt-tokens 24000 \
    --llm-model "$llm" --embed-model "$embed_alias"
}
