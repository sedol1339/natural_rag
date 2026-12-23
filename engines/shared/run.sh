unset INDEX_ONLY USE_INDEX REPLACE_INDEX AGENT_DATASET_ARGS DENSE_DATASET_ARGS
# Configs select the model and algorithms. Docker setup is shared across engines.
run_agent_api() {
  local model=$1 args=()
  local SANDBOXES=read SANDBOX_TOOLS=bash
  shift
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  case $model in
    thinking|tools)
      serve_models vllm "Qwen3.6-35B-A3B-BF16-$model" || return
      model=Qwen3.6-35B-A3B ;;
    Qwen4-35B-A3B) serve_models vllm "$model-FP8-thinking" || return ;;
    *) serve_models openrouter "$model" || return ;;
  esac
  while (( $# )); do
    case $1 in
      --tools) SANDBOX_TOOLS=$2; shift ;;
      --rerank-model)
        serve_models vllm "$2-BF16" || return
        args+=("$1" "$2")
        shift ;;
      --dense-top-k)
        serve_models vllm gte-multilingual-base-FP16 || return
        args+=(--dense-dir "${AGENT_DENSE_DIR:-/dense}" --dense-top-k "$2" --embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base)
        shift ;;
      *) args+=("$1") ;;
    esac
    shift
  done
  start_engine --adapter agent --tools "$SANDBOX_TOOLS" --llm-model "$model" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "${args[@]}"
}

run_longcontext_api() {
  local model=$1 position=$2
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  case $model in
    Qwen4-35B-A3B) serve_models vllm "$model-FP8${3:+-$3}" || return ;;
    *) serve_models openrouter "$model" || return ;;
  esac
  start_engine --adapter longcontext --llm-model "$model" --openai-base-url "$LLM_PROXY_URL/v1" \
    --guide-dir /llms --question-position "$position"
}

run_corpus_index() {
  local mode=$1 guide=${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}
  local SANDBOXES= SANDBOX_TOOLS=bash SANDBOX_SHARED_WORKSPACE=0 args=()
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  if [[ $mode != plain ]]; then
    serve_models openrouter "$guide" || return
    SANDBOXES=read
    args+=(--guide-model "$guide" --guide-steps "${AGENT_GUIDE_STEPS:-32}")
    if [[ $mode == roc || $mode == rocsub ]]; then
      SANDBOXES=read,write
      if [[ $mode == rocsub ]]; then
        serve_models vllm Qwen3.6-35B-A3B-BF16-tools || return
        SANDBOX_SHARED_WORKSPACE=1
        args+=(--llm-model Qwen3.6-35B-A3B)
      fi
      args+=(--roc-iterations "${AGENT_ROC_ITERATIONS:-20}")
    fi
  fi
  start_engine --adapter agent --mode "$mode" --tools bash --openai-base-url "$LLM_PROXY_URL/v1" "${args[@]}"
}

run_retrieval() {
  local adapter=$1 size=$2 args=() prev= arg
  shift 2
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  if [[ $adapter == dense ]]; then
    serve_models vllm gte-multilingual-base-FP16 || return
    args+=(--embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base)
  fi
  for arg in "$@"; do
    if [[ $prev == --rerank-model ]]; then
      serve_models vllm "$arg-BF16" || return
    fi
    prev=$arg
  done
  start_engine --adapter "$adapter" --openai-base-url "$LLM_PROXY_URL/v1" \
    --answer-model Qwen3.6-35B-A3B --chunk-size "$size" "${args[@]}" "$@"
}
