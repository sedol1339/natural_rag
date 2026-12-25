CONFIG_NAME=hipporag
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: HippoRAG builds the graph.
Inference: HippoRAG search (retrieval_top_k=200, qa_top_k=5, prompt budget 24,000 tokens).'

run_rest_api() {
  # HippoRAG selects its OpenAI embedding client by the text-embedding prefix.
  local embed_alias=text-embedding-$EMBEDDER
  prepare_rest_api "${HIPPORAG_IMAGE:-natural-rag-hipporag}" || return
  serve_pipeline_models || return
  serve_models vllm "$EMBEDDER-FP16" --alias "$embed_alias" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --vllm-embedding-truncation \
    --qa-prompt-tokens 24000 \
    --llm-model "$INDEXING_LLM" --answer-model "$INFERENCE_LLM" --embed-model "$embed_alias"
}
