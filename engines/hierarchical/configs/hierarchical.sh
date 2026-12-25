CONFIG_NAME=hierarchical
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: Build a record tree and embed titles, summaries, text, and keywords.
Inference: Select the top 15 nodes by maximum field cosine similarity. Include all ancestors, then add children until the selection reaches 30 nodes.'

run_rest_api() {
  prepare_rest_api "${HIERARCHICAL_IMAGE:-natural-rag-hierarchical}" || return
  serve_pipeline_models || return

  serve_models vllm "$EMBEDDER-FP16" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$EMBEDDER" \
    --llm-model "$INDEXING_LLM" --answer-model "$INFERENCE_LLM" \
    --max-completion-tokens 16384
}
