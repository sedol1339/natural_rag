# Подключайте через source после runs/common.sh и runs/set_paths.sh.

start_judge() {
  if [[ -z ${OUTPUT_DIR:-} ]]; then
    printf 'Подключите runs/set_paths.sh.\n' >&2
    return 1
  fi

  local model=${JUDGE_MODEL_NAME:-google/gemini-3-flash-preview} root started= replace=false
  root=$(realpath -m -- "$OUTPUT_DIR/requests") || return
  if [[ -z ${llm_proxy_pid:-} ]]; then
    start_llm_proxy || { stop_llm_proxy 1; return 1; }
    started=1
  elif [[ $LLM_PROXY_ROOT != "$root" ]]; then
    printf 'Прокси уже обслуживает каталог %s.\n' "$LLM_PROXY_ROOT" >&2
    return 1
  fi
  if [[ -z ${engine_container:-} ]]; then replace=true; fi
  if ! register_llm_model "$model" "" 0 "$replace"; then
    if [[ $started ]]; then stop_llm_proxy 1; fi
    return 1
  fi
  judge_proxy_pid=$llm_proxy_pid
  JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --api-key local --judge-model "$model" --concurrency 1)
}

stop_judge() {
  local status=${1:-0}
  [[ -n ${judge_proxy_pid:-} && $judge_proxy_pid == "${llm_proxy_pid:-}" ]] || return "$status"
  unset JUDGE_ARGS judge_proxy_pid
  [[ -z ${engine_container:-} ]] || return "$status"
  stop_llm_proxy "$status"
}

start_judge
