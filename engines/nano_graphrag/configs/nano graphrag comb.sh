CONFIG_NAME='nano graphrag comb'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Indexing: NanoGraphRAG builds the graph and generates community reports.
Inference:
- NanoGraphRAG local search over entities, relationships, and source chunks.
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.'
USE_INDEX=('nano graphrag:/index' plain:/plain 'dense 512:/dense' bm25:/bm25)

run_rest_api() {
  prepare_rest_api "${NANO_GRAPHRAG_IMAGE:-natural-rag-nano-graphrag}" || return
  serve_llm "$INFERENCE_LLM" || return
  serve_models vllm "$EMBEDDER-FP16" || return
  serve_models vllm "$RERANKER-BF16" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$INFERENCE_LLM" --embed-model "$EMBEDDER" --embedding-dim 768 \
    --query-mode local \
    --vllm-embedding-truncation \
    --structured-community-reports \
    --plain-dir /plain --dense-dir /dense --bm25-dir /bm25 \
    --dense-top-k 10 --rerank-model "$RERANKER"
}
