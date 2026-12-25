CONFIG_NAME='ragu local 30k'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: RAGU builds the graph with LLM summarization (chunk size 2048, overlap 0).
Inference: RAGU local search (qa_top_k=20, context budget 30,000 tokens, source chunks only).'

run_rest_api() {
  prepare_rest_api "${RAGU_IMAGE:-natural-rag-ragu}" || return
  LLM_CONTEXT_SIZE=${LLM_CONTEXT_SIZE:-40960} serve_pipeline_models || return
  serve_models vllm "$EMBEDDER-FP16" || return

  start_engine \
    --log-level "${RAGU_LOG_LEVEL:-TRACE}" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --builder-model-name "$INDEXING_LLM" --assistant-model-name "$INFERENCE_LLM" \
    --embedding-model-name "$EMBEDDER" --embedding-dim 768 --embed-batch-size 32 \
    --decision-model-name '' --openai-rate-min-delay 2 --openai-rate-max-simultaneous 10 \
    --max-completion-tokens auto --llm-cache /work \
    --index-params '{"simple_chunk_size":2048,"simple_chunk_overlap":0,"use_llm_summarization":true}' \
    --query-params '{"query_engine":"local","qa_top_k":20,"use_chunks":true,"use_summary":false,"context_budget":30000}'
}
