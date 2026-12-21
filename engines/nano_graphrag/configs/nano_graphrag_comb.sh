CONFIG_NAME=nano_graphrag_comb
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
