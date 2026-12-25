CONFIG_NAME='lightrag hybrid roc'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing:
- One Bash session generates llms.txt for inference.
- Separately, the heavy indexing model generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.
- LightRAG builds the graph from original documents and summaries.
Inference: LightRAG hybrid search combines local search over entities with global search over relationships. The context includes llms.txt.'
USE_INDEX=(llms:/llms roc:/roc)
REPLACE_INDEX=1

RESTART_FOR_INFERENCE=1

run_rest_api() {
  local llm=$INDEXING_LLM
  if [[ ${1:-index} == infer ]]; then llm=$INFERENCE_LLM; fi
  local args=(--guide-dir /index)
  if [[ $INDEX_MODE == replace ]]; then
    args=(--guide-dir /llms --roc-dir /roc)
  fi
  prepare_rest_api "${LIGHTRAG_IMAGE:-natural-rag-lightrag}" || return
  serve_llm "$llm" || return
  serve_models vllm "$EMBEDDER-FP16" || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$EMBEDDER" --embedding-dim 768 \
    --query-mode hybrid --structured-extraction \
    --extraction-timeout "${LIGHTRAG_EXTRACTION_TIMEOUT:-900}" \
    "${args[@]}"
}
