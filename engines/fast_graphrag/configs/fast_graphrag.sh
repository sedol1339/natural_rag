CONFIG_NAME=fast_graphrag
CONFIG_DESCRIPTION='Model (indexing): Qwen3.6-35B-A3B
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing: FastGraphRAG builds the graph.
Inference: FastGraphRAG search over entities, relationships, and source chunks.'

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
