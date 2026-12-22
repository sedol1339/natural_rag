CONFIG_NAME=hierarchical
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B builds a tree of records and answers using a subtree. Retrieval selects 15 nodes by matching the question against record fields with gte-multilingual-base, includes all ancestors, then adds child nodes until the selection reaches 30 nodes if space permits.'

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
