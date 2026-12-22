CONFIG_NAME=lightrag_hybrid_roc
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers using LightRAG hybrid mode, which combines local search over entities with global search over relationships.
LightRAG builds the graph from the original documents and topic summaries that Kimi K3 wrote over 20 consecutive Bash sessions.
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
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
