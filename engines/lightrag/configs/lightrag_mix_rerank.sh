CONFIG_NAME=lightrag_mix_rerank
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers using LightRAG mix mode, which combines entity and relationship search with vector search over chunk text.
LightRAG uses Qwen3-Reranker-0.6B to rerank chunks from graph and vector retrieval before assembling the context.'
USE_INDEX=(lightrag_hybrid:/index)

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return
  serve_models vllm Qwen3-Reranker-0.6B-BF16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --query-mode mix --structured-extraction \
    --native-rerank-model Qwen3-Reranker-0.6B \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" --no-llm-cache
}
