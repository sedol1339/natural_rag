CONFIG_NAME=lightrag_hybrid_roc
CONFIG_DESCRIPTION='Model (indexing): Qwen3.6-35B-A3B (graph) and Kimi K3 (guide and summaries)
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing:
- One Kimi K3 Bash session generates llms.txt for inference.
- Separately, Kimi K3 generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.
- LightRAG builds the graph from original documents and summaries.
Inference: LightRAG hybrid search combines local search over entities with global search over relationships. The context includes llms.txt.'
USE_INDEX=(llms:/llms roc:/roc)
REPLACE_INDEX=1

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  local args=(--guide-dir /index)
  if [[ $INDEX_MODE == replace ]]; then
    args=(--guide-dir /llms --roc-dir /roc)
  fi
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --query-mode hybrid --structured-extraction \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" \
    "${args[@]}"
}
