CONFIG_NAME='nano graphrag'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: NanoGraphRAG builds the graph and generates community reports.
Inference: NanoGraphRAG local search over entities, relationships, and source chunks.'

RESTART_FOR_INFERENCE=1

run_rest_api() {
  local llm=$INDEXING_LLM
  if [[ ${1:-index} == infer ]]; then llm=$INFERENCE_LLM; fi
  prepare_rest_api "${NANO_GRAPHRAG_IMAGE:-natural-rag-nano-graphrag}" || return
  serve_llm "$llm" || return
  serve_models vllm "$EMBEDDER-FP16" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$EMBEDDER" --embedding-dim 768 \
    --query-mode local \
    --vllm-embedding-truncation \
    --structured-community-reports
}
