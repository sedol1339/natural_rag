# Shared functions for starting a local HTTP engine from Bash.

# Set up temporary files and traps. After starting the server,
# the calling script stores $! in server_pid.
init_engine_runtime() {
  engine_error_log_lines=$1
  engine_log_dir=${2:-}
  if [[ -n $engine_log_dir ]]; then
    mkdir -p -- "$engine_log_dir" || return
    runtime_dir=$(mktemp -d -- "$engine_log_dir/engine.XXXXXX") || return
    printf 'Engine and model logs are in %s\n' "$runtime_dir" >&2
  else
    runtime_dir=$(mktemp -d) || return
  fi
  server_log=$runtime_dir/server.log
  port_file=$runtime_dir/port
  server_pid=
  server_log_pid=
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
  if [[ -n $server_log_pid ]]; then
    wait "$server_log_pid" || true
  elif (( status != 0 )) && [[ -f $server_log ]]; then
    tail -n "$engine_error_log_lines" "$server_log" >&2 || true
  fi
  if [[ -z $engine_log_dir ]]; then
    rm -rf -- "$runtime_dir"
  fi
}

wait_for_engine_port() {
  local timeout=$1 poll_interval=$2 port
  local deadline=$((SECONDS + timeout))
  until [[ -f $port_file ]] && IFS= read -r port < "$port_file"; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
      printf 'The engine server failed to start.\n' >&2
      return 1
    fi
    sleep "$poll_interval"
  done
  printf '%s\n' "$port"
}
