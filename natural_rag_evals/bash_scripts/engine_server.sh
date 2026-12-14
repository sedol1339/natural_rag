# Общие функции для запуска локального HTTP-движка из Bash.

# Подготавливает временные файлы и ловушки. После запуска сервера
# вызывающий скрипт записывает $! в server_pid.
init_engine_runtime() {
  engine_error_log_lines=$1
  runtime_dir=$(mktemp -d) || return
  server_log=$runtime_dir/server.log
  port_file=$runtime_dir/port
  server_pid=
  trap 'cleanup_engine_runtime "$?"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
}

cleanup_engine_runtime() {
  local status=$1
  if [[ -n $server_pid ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  if (( status != 0 )) && [[ -f $server_log ]]; then
    tail -n "$engine_error_log_lines" "$server_log" >&2 || true
  fi
  rm -rf -- "$runtime_dir"
}

wait_for_engine_port() {
  local timeout=$1 poll_interval=$2 port
  local deadline=$((SECONDS + timeout))
  until [[ -f $port_file ]] && IFS= read -r port < "$port_file"; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
      printf 'Сервер движка не запустился.\n' >&2
      return 1
    fi
    sleep "$poll_interval"
  done
  printf '%s\n' "$port"
}
