CONFIG_NAME=nano_graphrag_comb
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers using entities, relationships, and associated passages retrieved by NanoGraphRAG local search.
Dense retrieval (gte-multilingual-base, cosine similarity) and BM25 each retrieve 30 chunks (512-token chunks, 64-token overlap). Reciprocal rank fusion (RRF, k=60) combines the rankings. Qwen3-Reranker-0.6B reranks the top 30 candidates and selects 10 for the context.'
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
