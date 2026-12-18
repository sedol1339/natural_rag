# Подключайте через source после runs/common.sh и runs/set_paths.sh.

start_judge() {
  if [[ -z ${OUTPUT_DIR:-} ]]; then
    printf 'Подключите runs/set_paths.sh.\n' >&2
    return 1
  fi

  local model=${JUDGE_MODEL_NAME:-google/gemini-3-flash-preview}
  configure_llm_proxy || return
  register_llm_model "$model" || return
  judge_proxy_pid=$llm_proxy_pid
  JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --api-key local --judge-model "$model" --concurrency 1)
}

stop_judge() {
  local status=${1:-0}
  [[ -n ${judge_proxy_pid:-} && $judge_proxy_pid == "${llm_proxy_pid:-}" ]] || return "$status"
  unset JUDGE_ARGS judge_proxy_pid
  [[ -z ${engine_container:-} ]] || return "$status"
  stop_models "$status"
}

start_judge
