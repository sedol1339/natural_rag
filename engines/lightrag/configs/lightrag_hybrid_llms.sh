CONFIG_NAME=lightrag_hybrid_llms
CONFIG_DESCRIPTION='Model (indexing): Qwen3.6-35B-A3B (graph) and Kimi K3 (guide)
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing:
- A single Kimi K3 Bash session generates llms.txt.
- LightRAG builds the graph.
Inference: LightRAG hybrid search combines local search over entities with global search over relationships. The context includes llms.txt.'
USE_INDEX=(lightrag_hybrid:/index llms:/llms)

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --query-mode hybrid --structured-extraction \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" \
    --guide-dir /llms --no-llm-cache
}
