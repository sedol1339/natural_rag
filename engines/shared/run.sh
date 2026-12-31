unset INDEX_ONLY USE_INDEX REPLACE_INDEX AGENT_DATASET_ARGS DENSE_DATASET_ARGS
# Configs select algorithms and local generation modes. Docker setup is shared across engines.
run_agent_api() {
  local mode=$1 args=()
  local SANDBOXES=read SANDBOX_TOOLS=bash
  shift
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  serve_llm "$INFERENCE_LLM" "$mode" || return
  while (( $# )); do
    case $1 in
      --tools) SANDBOX_TOOLS=$2; shift ;;
      --rerank-model)
        serve_models vllm "$2-BF16" || return
        args+=("$1" "$2")
        shift ;;
      --dense-top-k)
        serve_models vllm "$EMBEDDER-FP16" || return
        args+=(--dense-dir "${AGENT_DENSE_DIR:-/dense}" --dense-top-k "$2" --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$EMBEDDER")
        shift ;;
      *) args+=("$1") ;;
    esac
    shift
  done
  start_engine --adapter agent --tools "$SANDBOX_TOOLS" --llm-model "$INFERENCE_LLM" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "${args[@]}"
}

run_longcontext_api() {
  local position=$1 mode=${2:-} args=()
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  serve_llm "$INFERENCE_LLM" "$mode" || return
  if [[ ${USE_EMBEDDER:-0} == 1 ]]; then
    serve_models vllm "$EMBEDDER-FP16" || return
    args+=(--embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$EMBEDDER")
  fi
  start_engine --adapter longcontext --llm-model "$INFERENCE_LLM" --openai-base-url "$LLM_PROXY_URL/v1" \
    --guide-dir /llms --question-position "$position" "${args[@]}" "${@:3}"
}

run_corpus_index() {
  local mode=$1
  local SANDBOXES= SANDBOX_TOOLS=bash SANDBOX_SHARED_WORKSPACE=0 args=()
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  if [[ $mode != plain ]]; then
    serve_llm "$INDEXING_HEAVY_LLM" tools || return
    SANDBOXES=read
    args+=(--guide-model "$INDEXING_HEAVY_LLM" --guide-steps "${AGENT_GUIDE_STEPS:-32}")
    if [[ $mode == roc || $mode == rocsub ]]; then
      SANDBOXES=read,write
      if [[ $mode == rocsub ]]; then
        serve_llm "$INDEXING_LLM" tools || return
        SANDBOX_SHARED_WORKSPACE=1
        args+=(--llm-model "$INDEXING_LLM")
      fi
      args+=(--roc-iterations "${AGENT_ROC_ITERATIONS:-20}")
    fi
  fi
  start_engine --adapter agent --mode "$mode" --tools bash --openai-base-url "$LLM_PROXY_URL/v1" "${args[@]}"
}

run_retrieval() {
  local adapter=$1 size=$2 mode= args=() preflight=() prev= arg
  shift 2
  if [[ ${1:-} == --llm-mode ]]; then
    mode=$2
    shift 2
  fi
  if [[ $adapter == dense && ${WARM_QWEN4_DENSE:-0} == 1 && -n ${RUNNER_WARM_REVISION:-} ]]; then
    preflight=(prepare_warm_dense "$mode")
  fi
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" "${preflight[@]}" || return
  serve_llm "$INFERENCE_LLM" "$mode" || return
  if [[ $adapter == dense ]]; then
    serve_models vllm "$EMBEDDER-FP16" || return
    args+=(--embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$EMBEDDER")
  fi
  for arg in "$@"; do
    if [[ $prev == --rerank-model ]]; then
      serve_models vllm "$arg-BF16" || return
    fi
    prev=$arg
  done
  start_engine --adapter "$adapter" --openai-base-url "$LLM_PROXY_URL/v1" \
    --answer-model "$INFERENCE_LLM" --chunk-size "$size" "${args[@]}" "$@"
}
