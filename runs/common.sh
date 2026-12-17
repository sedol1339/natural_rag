# Общие функции запуска из корня репозитория в Bash.
source natural_rag_evals/bash_scripts/engine_server.sh

ENGINE_PORT=8080
JUDGE_ARGS=(--base-url https://openrouter.ai/api/v1
            --judge-model google/gemini-3-flash-preview --concurrency 1)
work_dir_override=${WORK_DIR:-}
VLLM_BIN=${VLLM_BIN:-vllm}
VLLM_STARTUP_TIMEOUT=${VLLM_STARTUP_TIMEOUT:-2700}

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
  init_engine_runtime 40 "${ENGINE_LOG_DIR:-}" || return
  vllm_pids=()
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
  local name path port
  local paths=("$1") ports=("$2")
  if (( $# == 4 )); then
    paths=("$1" "$2")
    ports=("$3" "$4")
  fi
  for name in "$VLLM_BIN" setsid; do
    command -v "$name" >/dev/null || { printf 'Команда %s не найдена.\n' "$name" >&2; return 1; }
  done
  for path in "${paths[@]}"; do
    [[ -d $path ]] || { printf 'Каталог модели не найден: %s\n' "$path" >&2; return 1; }
  done
  if [[ ! $VLLM_STARTUP_TIMEOUT =~ ^[1-9][0-9]{0,8}$ ]]; then
    printf 'VLLM_STARTUP_TIMEOUT должен задавать положительное число секунд.\n' >&2
    return 2
  fi
  for port in "${ports[@]}"; do
    if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 || port == ENGINE_PORT )); then
      printf 'Недопустимый порт vLLM: %s\n' "$port" >&2
      return 2
    fi
  done
  if (( ${#ports[@]} == 2 )) && [[ ${ports[0]} == "${ports[1]}" ]]; then
    printf 'Для моделей нужны разные порты.\n' >&2
    return 2
  fi
}

start_vllm() {
  local model=$1 path=$2 port=$3 gpus=$4 key=$5
  shift 5
  local pid deadline=$((SECONDS + VLLM_STARTUP_TIMEOUT)) monitor=
  printf 'Запуск vLLM для %s на порту %s…\n' "$model" "$port" >&2
  # Без job control setsid сохраняет PID при переходе в новую группу.
  if [[ $- == *m* ]]; then monitor=1; set +m; fi
  CUDA_VISIBLE_DEVICES="$gpus" setsid "$VLLM_BIN" serve "$path" \
    --host 127.0.0.1 --port "$port" --served-model-name "$model" \
    --api-key "$key" "$@" >"$runtime_dir/vllm-$port.log" 2>&1 &
  pid=$!
  vllm_pids+=("$pid")
  if [[ $monitor ]]; then set -m; fi
  while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do
    if curl --noproxy '*' -fs --max-time 2 -o /dev/null \
      -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/models"; then
      return 0
    fi
    sleep 1
  done
  printf 'vLLM для %s не запустился на порту %s.\n' "$model" "$port" >&2
  stop_rest_api 1
  return 1
}

start_engine() {
  # Сеть хоста даёт контейнеру доступ к локальным API моделей.
  docker create --name "$engine_container" --network host "${docker_user_args[@]}" \
    "${engine_docker_args[@]}" \
    --env OPENAI_API_KEY --env EMBED_API_KEY \
    --mount "type=bind,\"src=${index_dir//\"/\"\"}\",dst=/index" \
    --mount "type=bind,\"src=${work_dir//\"/\"\"}\",dst=/work" \
    "$engine_image" --host 127.0.0.1 --port "$ENGINE_PORT" "$@" >/dev/null || {
      stop_rest_api 1
      return 1
    }
  docker start -a "$engine_container" >>"$server_log" 2> >(tee -a -- "$server_log" >&2) &
  server_pid=$!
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
  local status=${1:-0} pid log deadline
  [[ -n ${engine_container:-} ]] || return 0
  trap - EXIT INT TERM
  docker stop --time 2 "$engine_container" >/dev/null 2>&1 || true
  docker rm -f "$engine_container" >/dev/null 2>&1 || true
  engine_container=
  local container
  for container in "${aux_containers[@]}"; do
    docker stop "$container" >/dev/null 2>&1 || true
    docker rm -f "$container" >/dev/null 2>&1 || true
  done
  aux_containers=()
  for pid in "${vllm_pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  deadline=$((SECONDS + 10))
  for pid in "${vllm_pids[@]}"; do
    while kill -0 -- "-$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.1; done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  if (( status != 0 )); then
    for log in "$runtime_dir"/vllm-*.log; do
      [[ -f $log ]] || continue
      printf '\nПоследние строки %s\n' "${log##*/}" >&2
      tail -n "$engine_error_log_lines" "$log" >&2 || true
    done
  fi
  cleanup_engine_runtime "$status"
}
