CONFIG_NAME='bl question router'
INFER_ONLY=1
AGENT_DATASET_ARGS=(--no-agent-description)
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference-only route decisions from the question using Qwen 3.5 4B. Invalid or empty decisions and timeouts fall back to Dense Docs.'

run_rest_api() {
  case ${DATASET_NAME:-} in
    bl|bl_tiny|musique_ans) ;;
    *) echo 'bl question router supports bl, bl_tiny, and musique_ans' >&2; return 2 ;;
  esac
  if [[ $INFERENCE_LLM != Qwen3.5-4B ]]; then
    echo 'bl question router requires the Qwen 3.5 4B inference model' >&2
    return 2
  fi
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  serve_llm "$INFERENCE_LLM" || return
  start_engine --route-question --openai-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$INFERENCE_LLM" --max-completion-tokens 12 --model-timeout 60
}
