source engines/shared/run.sh || return
CONFIG_NAME='bl evidence router'
INFER_ONLY=1
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference-only route decisions using Qwen 3.5 4B and the same evidence as Dense Docs.'
USE_INDEX=('dense 128:/index' plain:/plain)
INFER_ARGS=(--answer-timeout 300)

run_rest_api() {
  case ${DATASET_NAME:-} in
    bl|bl_tiny) ;;
    *) echo 'bl evidence router supports bl and bl_tiny' >&2; return 2 ;;
  esac
  if [[ $INFERENCE_LLM != Qwen3.5-4B || $EMBEDDER != gte-multilingual-base ]]; then
    echo 'bl evidence router requires Qwen 3.5 4B and the GTE embedder' >&2
    return 2
  fi
  local LLM_GPU_MEMORY_UTILIZATION=${LLM_GPU_MEMORY_UTILIZATION:-0.85}
  run_retrieval dense 128 --top-k 20 --merge-overlap-from /plain --merge-doc-max-tokens 6500 --route-evidence
}
