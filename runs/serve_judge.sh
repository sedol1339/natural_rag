# Подключайте через source после runs/common.sh и runs/set_paths.sh.

start_judge() {
  if [[ -n ${engine_container:-} || -n ${llm_proxy_pid:-} ]]; then
    printf 'Остановите движок или предыдущего судью перед запуском.\n' >&2
    return 1
  fi
  if [[ -z ${OPENROUTER_KEY:-} ]]; then
    printf 'Укажите OPENROUTER_KEY перед запуском судьи.\n' >&2
    return 1
  fi
  if [[ -z ${OUTPUT_DIR:-} ]]; then
    printf 'Подключите runs/set_paths.sh.\n' >&2
    return 1
  fi

  local model=${JUDGE_MODEL_NAME:-google/gemini-3-flash-preview}
  judge_runtime_dir=$(mktemp -d) || return
  local runtime_dir=$judge_runtime_dir
  trap 'stop_judge "$?"' EXIT
  if [[ $- == *i* ]]; then
    trap 'stop_judge 130' INT
    trap 'stop_judge 143' TERM
  else
    trap 'exit 130' INT
    trap 'exit 143' TERM
  fi

  if ! start_llm_proxy evaluate || ! serve_model openrouter "$model"; then
    stop_judge 1
    return 1
  fi
  JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --api-key local --judge-model "$model" --concurrency 1)
}

stop_judge() {
  local status=${1:-0}
  [[ -n ${judge_runtime_dir:-} ]] || return "$status"
  trap - EXIT INT TERM
  stop_llm_proxy || status=1
  if (( status != 0 )) && [[ -f $judge_runtime_dir/proxy.log ]]; then
    tail -n 40 -- "$judge_runtime_dir/proxy.log" >&2 || true
  fi
  rm -rf -- "$judge_runtime_dir"
  unset judge_runtime_dir JUDGE_ARGS
  return "$status"
}

start_judge
