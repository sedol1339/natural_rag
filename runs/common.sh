# Общие функции запуска из корня репозитория в Bash.
source natural_rag_evals/bash_scripts/engine_server.sh

ENGINE_PORT=8080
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
  configure_llm_proxy || return
  init_engine_runtime 40 "${ENGINE_LOG_DIR:-}" || return
  vllm_pids=()
  engine_uses_llm_proxy=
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

start_llm_proxy() {
  local owner_pid=$BASHPID deadline=$((SECONDS + 20)) health
  if [[ -n ${llm_proxy_pid:-} ]] && kill -0 "$llm_proxy_pid" 2>/dev/null; then
    return 0
  fi
  LLM_PROXY_PORT=${LLM_PROXY_PORT:-8100}
  LLM_PROXY_URL=http://127.0.0.1:$LLM_PROXY_PORT
  llm_proxy_log=${LLM_PROXY_LOG_FILE:-generated/llm-proxy.log}
  mkdir -p -- "$(dirname -- "$llm_proxy_log")" || return
  llm_vllm_key=$(python -c 'import secrets; print(secrets.token_hex())') || return
  unset LLM_PROXY_ROOT
  export LLM_PROXY_URL
  LLM_PROXY_PORT=$LLM_PROXY_PORT LLM_VLLM_KEY=$llm_vllm_key \
    LLM_PROXY_OWNER_PID=$owner_pid LLM_PROXY_LOG_DIRECTORY= \
    OPENROUTER_KEY=${OPENROUTER_KEY:-} OPENROUTER_PROXY=${OPENROUTER_PROXY:-} \
    LLM_LOG_EMBEDDINGS=${LLM_LOG_EMBEDDINGS:-off} \
    python -m natural_rag_evals.llm_http_proxy >>"$llm_proxy_log" 2>&1 &
  llm_proxy_pid=$!
  while kill -0 "$llm_proxy_pid" 2>/dev/null && (( SECONDS < deadline )); do
    if health=$(curl --noproxy '*' -fs --max-time 2 "$LLM_PROXY_URL/admin/health") &&
       [[ $health == "{\"pid\":$llm_proxy_pid}" ]]; then
      return 0
    fi
    sleep 0.1
  done
  printf 'Прокси моделей не запустился.\n' >&2
  stop_llm_proxy 1
}

configure_llm_proxy() {
  local root payload
  start_llm_proxy || return
  root=$(realpath -m -- "${OUTPUT_DIR:?Подключите runs/set_paths.sh}/requests") || return
  [[ ${LLM_PROXY_ROOT:-} != "$root" ]] || return 0
  if [[ -n ${engine_container:-} && -n ${LLM_PROXY_ROOT:-} ]]; then
    printf 'Прокси уже обслуживает каталог %s.\n' "$LLM_PROXY_ROOT" >&2
    return 1
  fi
  mkdir -p -- "$root" || return
  payload=$(python -c 'import json, sys; print(json.dumps({"root": sys.argv[1]}))' "$root") || return
  curl --noproxy '*' -fsS --max-time 600 -o /dev/null \
    -H 'Content-Type: application/json' -d "$payload" "$LLM_PROXY_URL/admin/logging/root" || return
  export LLM_PROXY_ROOT=$root
}

stop_llm_proxy() {
  local status=${1:-0}
  if [[ -n ${llm_proxy_pid:-} ]]; then
    kill -TERM "$llm_proxy_pid" 2>/dev/null || true
    wait "$llm_proxy_pid" || status=1
    llm_proxy_pid=
  fi
  if (( status != 0 )) && [[ -f ${llm_proxy_log:-} ]]; then
    printf '\nПоследние строки %s\n' "$llm_proxy_log" >&2
    tail -n 40 -- "$llm_proxy_log" >&2 || true
  fi
  unset LLM_PROXY_URL LLM_PROXY_ROOT llm_vllm_key llm_proxy_log JUDGE_ARGS judge_proxy_pid
  return "$status"
}

register_llm_model() {
  local model=$1 backend=${2:-openrouter} port=${3:-0} replace=${4:-false} payload
  payload=$(OPENROUTER_KEY=${OPENROUTER_KEY:-} OPENROUTER_PROXY=${OPENROUTER_PROXY:-} \
    python -c 'import json, os, sys
model, backend, port, replace = sys.argv[1:]
route = dict(model=model, backend=backend, port=int(port), replace=replace == "true")
if backend == "openrouter":
    route["api_key"] = os.environ["OPENROUTER_KEY"]
    route["proxy"] = os.environ["OPENROUTER_PROXY"]
print(json.dumps(route))' "$model" "$backend" "$port" "$replace") || return
  printf '%s' "$payload" | curl --noproxy '*' -fsS --max-time 10 -o /dev/null \
    -H 'Content-Type: application/json' --data-binary @- "$LLM_PROXY_URL/admin/models"
}

serve_model() {
  local backend=$1 model=$2 port=0 path gpus
  shift 2
  if [[ $backend == local ]]; then
    path=${MODEL_PATH:-${MODELS_DIR:?Укажите MODELS_DIR}/$model}
    gpus=${MODEL_GPUS-${CUDA_VISIBLE_DEVICES-0}}
    port=${MODEL_PORT:-}
    if [[ -z $port ]]; then
      port=$(python -c 'import socket; print(socket.create_server(("127.0.0.1", 0)).getsockname()[1])') || return
    fi
    check_vllm "$path" "$port" || { stop_rest_api 1; return 1; }
    python -c 'import socket, sys; socket.create_server(("127.0.0.1", int(sys.argv[1]))).close()' \
      "$port" || { stop_rest_api 1; return 1; }
    start_vllm "$model" "$path" "$port" "$gpus" "$llm_vllm_key" "$@" || return
  elif [[ $backend != openrouter || -z ${OPENROUTER_KEY:-} ]]; then
    printf 'Проверьте backend (%s) и OPENROUTER_KEY.\n' "$backend" >&2
    stop_rest_api 1
    return 1
  fi
  register_llm_model "$model" "$backend" "$port" || {
      stop_rest_api 1
      return 1
    }
  engine_uses_llm_proxy=1
}

start_engine() {
  if [[ -n ${engine_uses_llm_proxy:-} ]]; then
    local -x OPENAI_API_KEY=local EMBED_API_KEY=local
  fi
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

stop_models() {
  local status=${1:-0} pid deadline
  if [[ -n ${llm_proxy_pid:-} ]]; then
    curl --noproxy '*' -fsS --max-time 600 -o /dev/null \
      -H 'Content-Type: application/json' -d '{}' "$LLM_PROXY_URL/admin/models/stop" || status=1
  fi
  unset JUDGE_ARGS judge_proxy_pid
  for pid in "${vllm_pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  deadline=$((SECONDS + 10))
  for pid in "${vllm_pids[@]}"; do
    while kill -0 -- "-$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.1; done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  vllm_pids=()
  return "$status"
}

stop_rest_api() {
  local status=${1:-0} log container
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
  engine_uses_llm_proxy=
  stop_models "$status" || status=$?
  if (( status != 0 )); then
    for log in "$runtime_dir"/vllm-*.log; do
      [[ -f $log ]] || continue
      printf '\nПоследние строки %s\n' "${log##*/}" >&2
      tail -n "$engine_error_log_lines" "$log" >&2 || true
    done
  fi
  cleanup_engine_runtime "$status"
  return "$status"
}

start_llm_proxy
