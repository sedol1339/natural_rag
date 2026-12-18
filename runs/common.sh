# Общие функции запуска из корня репозитория в Bash.
source natural_rag_evals/bash_scripts/engine_server.sh

ENGINE_PORT=8080
work_dir_override=${WORK_DIR:-}
export LLM_PROXY_PORT=${LLM_PROXY_PORT:-8100}
export LLM_PROXY_URL=http://127.0.0.1:$LLM_PROXY_PORT

prepare_rest_api() {
  if [[ -n ${engine_container:-} ]]; then
    printf 'Сначала вызовите stop_rest_api.\n' >&2
    return 1
  fi
  engine_image=$1
  docker image inspect "$engine_image" >/dev/null || return
  local security
  security=$(docker info --format '{{json .SecurityOptions}}') || return
  docker_user_args=()
  # В rootless Docker UID 0 контейнера соответствует пользователю хоста.
  if [[ $security != *name=rootless* ]]; then
    docker_user_args=(--user "$(id -u):$(id -g)")
  fi
  command -v curl >/dev/null || { printf 'Нужен curl.\n' >&2; return 1; }
  # Не принять за запущенный движок чужой сервер на том же порту.
  python -c 'import socket, sys; socket.create_server(("127.0.0.1", int(sys.argv[1]))).close()' "$ENGINE_PORT" || return

  index_dir=$(realpath -m -- "${INDEX_DIR:?Подключите runs/set_paths.sh}") || return
  work_dir=$(realpath -m -- "${WORK_DIR:?Подключите runs/set_paths.sh}") || return
  if [[ $work_dir/ == "${index_dir%/}/"* || $index_dir/ == "${work_dir%/}/"* ]]; then
    printf 'INDEX_DIR и WORK_DIR должны быть отдельными, невложенными каталогами.\n' >&2
    return 1
  fi
  mkdir -p -- "$index_dir" "$work_dir" || return
  configure_llm_proxy || return
  init_engine_runtime 40 "${ENGINE_LOG_DIR:-}" || return
  aux_containers=()
  engine_docker_args=()
  engine_container="natural-rag-${runtime_dir##*/}"
  trap 'stop_rest_api "$?"' EXIT
  if [[ $- == *i* ]]; then
    trap 'stop_rest_api 130' INT
    trap 'stop_rest_api 143' TERM
  fi
}

check_vllm() {
  # Один сервер: path port. Два сервера: path path port port.
  local path port
  local paths=("$1") ports=("$2")
  if (( $# == 4 )); then
    paths=("$1" "$2")
    ports=("$3" "$4")
  fi
  for path in "${paths[@]}"; do
    [[ -d $path ]] || { printf 'Каталог модели не найден: %s\n' "$path" >&2; return 1; }
  done
  for port in "${ports[@]}"; do
    if [[ ! $port =~ ^[1-9][0-9]{0,4}$ || $port == "${LLM_PROXY_PORT:-8100}" ]] ||
       (( port > 65535 || port == ENGINE_PORT )); then
      printf 'Недопустимый порт vLLM: %s\n' "$port" >&2
      return 2
    fi
  done
  if (( ${#ports[@]} == 2 )) && [[ ${ports[0]} == "${ports[1]}" ]]; then
    printf 'Для моделей нужны разные порты.\n' >&2
    return 2
  fi
}

start_llm_proxy() {
  local deadline=$((SECONDS + 20))
  if ! curl --noproxy '*' -fs --max-time 2 -o /dev/null "$LLM_PROXY_URL/admin/health"; then
    if [[ -f ${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/natural-rag-models@.service ]]; then
      systemctl --user start "natural-rag-models@$LLM_PROXY_PORT.service" || return
    else
      mkdir -p generated || return
      # Отдельная сессия без дескрипторов терминала и ключей клиента.
      env -u OPENAI_API_KEY -u OPENROUTER_KEY -u OPENROUTER_PROXY \
        -u LLM_PROXY_ROOT -u LLM_PROXY_LOG_DIRECTORY \
        VLLM_BIN="${VLLM_BIN:-vllm}" VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-2700}" \
        setsid -f python -m natural_rag_evals.serve_models \
        </dev/null >>"generated/llm-proxy-$LLM_PROXY_PORT.log" 2>&1 || return
    fi
    until curl --noproxy '*' -fs --max-time 2 -o /dev/null "$LLM_PROXY_URL/admin/health"; do
      if (( SECONDS >= deadline )); then
        printf 'Не удалось запустить прокси на %s\n' "$LLM_PROXY_URL" >&2
        return 1
      fi
      sleep 0.1
    done
  fi
}

configure_llm_proxy() {
  local root
  start_llm_proxy || return
  root=$(realpath -m -- "${OUTPUT_DIR:?Подключите runs/set_paths.sh}/requests") || return
  mkdir -p -- "$root" || return
  LLM_PROXY_ROOT="$root" LLM_LOG_EMBEDDINGS=${LLM_LOG_EMBEDDINGS:-off} \
    python -m natural_rag_evals.serve_models.control logging/root || return
  export LLM_PROXY_ROOT=$root
}

serve_model() {
  configure_llm_proxy || return
  MODELS_DIR=${MODELS_DIR:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0} \
    OPENROUTER_KEY=${OPENROUTER_KEY:-} OPENROUTER_PROXY=${OPENROUTER_PROXY:-} \
    python -m natural_rag_evals.serve_models.control serve "$@"
}

serve_qwen_dflash() {
  local target=Qwen3.6-35B-A3B-MTP-GGUF/BF16/Qwen3.6-35B-A3B-BF16-00001-of-00002.gguf
  local draft=Qwen3.6-35B-A3B-DFlash-GGUF/Qwen3.6-35B-A3B-DFlash-F16.gguf
  local file
  for file in "$target" "${target/00001-of-00002/00002-of-00002}" "$draft"; do
    [[ -f $MODEL_PATH/$file ]] || { printf 'GGUF не найден: %s\n' "$MODEL_PATH/$file" >&2; return 1; }
  done
  serve_model llama "$1" --model "/models/$target" --model-draft "/models/$draft" \
    --spec-type draft-dflash --spec-draft-n-max 5 \
    -ngl 99 -c "${LLM_CONTEXT_SIZE:-32768}" -np 1 -fa on --no-mmproj \
    --no-cache-prompt --reasoning off --chat-template-kwargs '{"enable_thinking":false}' \
    --temp 1 --top-k 20 --top-p 0.95 --min-p 0 --repeat-penalty 1
}

stop_models() {
  python -m natural_rag_evals.serve_models.control models/stop
}

start_engine() {
  local -x OPENAI_API_KEY=local EMBED_API_KEY=local
  server_log=$(realpath -m -- "$server_log") || return
  touch -- "$server_log" || return
  # Сеть хоста даёт контейнеру доступ к локальным API моделей.
  docker create --name "$engine_container" --network host "${docker_user_args[@]}" \
    "${engine_docker_args[@]}" \
    --env OPENAI_API_KEY --env EMBED_API_KEY \
    --env PYTHONUNBUFFERED=1 --env NATURAL_RAG_SERVER_LOG=/run/natural-rag-server.log \
    --mount "type=bind,\"src=${server_log//\"/\"\"}\",dst=/run/natural-rag-server.log" \
    --mount "type=bind,\"src=${index_dir//\"/\"\"}\",dst=/index" \
    --mount "type=bind,\"src=${work_dir//\"/\"\"}\",dst=/work" \
    "$engine_image" --host 127.0.0.1 --port "$ENGINE_PORT" "$@" >/dev/null || {
      stop_rest_api 1
      return 1
    }
  docker start -a "$engine_container" >>"$server_log" 2> >(tee -a -- "$server_log" >&2) &
  server_pid=$!
  export NATURAL_RAG_SERVER_LOG="$server_log"
  printf 'Лог движка: tail -f %q\n' "$server_log" >&2
  local deadline=$((SECONDS + 60))
  while kill -0 "$server_pid" 2>/dev/null && (( SECONDS < deadline )); do
    if curl --noproxy '*' -fs --max-time 2 -o /dev/null "http://127.0.0.1:$ENGINE_PORT/v1/health"; then
      return 0
    fi
    sleep 0.1
  done
  printf 'Сервер движка не запустился.\n' >&2
  stop_rest_api 1
  return 1
}

stop_rest_api() {
  local status=${1:-0} container
  [[ -n ${engine_container:-} ]] || return "$status"
  trap - EXIT INT TERM
  docker stop --time 2 "$engine_container" >/dev/null 2>&1 || true
  docker rm -f "$engine_container" >/dev/null 2>&1 || true
  engine_container=
  for container in "${aux_containers[@]}"; do
    docker stop "$container" >/dev/null 2>&1 || true
    docker rm -f "$container" >/dev/null 2>&1 || true
  done
  aux_containers=()
  if [[ ${KEEP_MODELS:-0} == 1 && $status == 0 ]]; then
    python -m natural_rag_evals.serve_models.control models/release || status=1
  else
    stop_models || status=1
  fi
  cleanup_engine_runtime "$status"
  unset NATURAL_RAG_SERVER_LOG
  return "$status"
}
