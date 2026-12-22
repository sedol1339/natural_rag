CONFIG_NAME=nano_graphrag_comb
CONFIG_DESCRIPTION='Model (indexing): Qwen3.6-35B-A3B
Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Indexing: NanoGraphRAG builds the graph and generates community reports.
Inference:
- NanoGraphRAG local search over entities, relationships, and source chunks.
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.'
USE_INDEX=(nano_graphrag:/index plain:/plain dense_512:/dense bm25:/bm25)

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${NANO_GRAPHRAG_IMAGE:-natural-rag-nano-graphrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return
  serve_models vllm Qwen3-Reranker-0.6B-BF16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --query-mode local \
    --vllm-embedding-truncation \
    --structured-community-reports \
    --plain-dir /plain --dense-dir /dense --bm25-dir /bm25 \
    --dense-top-k 10 --rerank-model Qwen3-Reranker-0.6B
}
