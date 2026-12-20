# Конфиги выбирают модель и алгоритмы. Подготовка Docker общая для движков.
run_agent_api() {
  local model=$1 guide= args=()
  local SANDBOXES=read SANDBOX_TOOLS=bash
  shift
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  case $model in
    thinking|tools)
      serve_models vllm "Qwen3.6-35B-A3B-BF16-$model" || return
      model=Qwen3.6-35B-A3B ;;
    *) serve_models openrouter "$model" || return ;;
  esac
  while (( $# )); do
    case $1 in
      --tools) SANDBOX_TOOLS=$2; shift ;;
      --dense-top-k)
        serve_models vllm gte-multilingual-base-FP16 || return
        args+=(--dense-top-k "$2" --embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base)
        shift ;;
      --guide) guide=${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3} ;;
      --roc)
        SANDBOXES=read,write
        args+=(--roc-iterations "${AGENT_ROC_ITERATIONS:-20}") ;;
      *) args+=("$1") ;;
    esac
    shift
  done
  if [[ -n $guide ]]; then
    if [[ $guide != "$model" ]]; then serve_models openrouter "$guide" || return; fi
    args+=(--guide-model "$guide" --guide-steps "${AGENT_GUIDE_STEPS:-32}")
  fi
  start_engine --tools "$SANDBOX_TOOLS" --llm-model "$model" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "${args[@]}"
}
