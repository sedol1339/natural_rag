# Подключайте через source после runs/common.sh и runs/set_paths.sh.

start_judge() {
  if [[ -n ${engine_container:-} || -n ${llm_proxy_pid:-} ]]; then
    printf 'Остановите движок или предыдущего судью перед запуском.\n' >&2
    return 1
  fi
  if [[ -z ${OUTPUT_DIR:-} ]]; then
    printf 'Подключите runs/set_paths.sh.\n' >&2
    return 1
  fi

  local model=${JUDGE_MODEL_NAME:-google/gemini-3-flash-preview}
  if ! LLM_PROXY_RESET_DIRECTORY=evaluate LLM_PROXY_REQUIRE_PARAMETERS=1 \
    start_llm_proxy 'evaluate/{header:X-Natural-RAG-Question-Index}/raw' "$model"; then
    stop_llm_proxy 1
    return 1
  fi
  judge_proxy_pid=$llm_proxy_pid
  JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --api-key local --judge-model "$model" --concurrency 1)
}

stop_judge() {
  local status=${1:-0}
  [[ -n ${judge_proxy_pid:-} && $judge_proxy_pid == "${llm_proxy_pid:-}" ]] || return "$status"
  unset JUDGE_ARGS judge_proxy_pid
  stop_llm_proxy "$status"
}

start_judge
