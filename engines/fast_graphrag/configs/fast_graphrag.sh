CONFIG_NAME=fast_graphrag
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers using entities, relationships, and passages that FastGraphRAG retrieves from the corpus graph with gte-multilingual-base embeddings.'

run_rest_api() {
  local llm=${LLM_MODEL_NAME:-Qwen3.6-35B-A3B} embedder=gte-multilingual-base
  prepare_rest_api "${FAST_GRAPHRAG_IMAGE:-natural-rag-fast-graphrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 --alias "$llm" || return
  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768
}
