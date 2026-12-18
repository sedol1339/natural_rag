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
  judge_saved_api_key=${OPENAI_API_KEY-}
  judge_had_api_key=${OPENAI_API_KEY+x}
  judge_api_key_attrs=
  if [[ -v OPENAI_API_KEY ]]; then
    judge_api_key_attrs=${OPENAI_API_KEY@a}
  fi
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
  export OPENAI_API_KEY=$LLM_PROXY_KEY
  JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --judge-model "$model" --concurrency 1)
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
  if [[ $judge_had_api_key ]]; then
    OPENAI_API_KEY=$judge_saved_api_key
    if [[ $judge_api_key_attrs != *x* ]]; then
      export -n OPENAI_API_KEY
    fi
  else
    unset OPENAI_API_KEY
  fi
  unset judge_runtime_dir judge_had_api_key judge_saved_api_key judge_api_key_attrs JUDGE_ARGS
  return "$status"
}

start_judge
