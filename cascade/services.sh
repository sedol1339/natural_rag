#!/usr/bin/env bash
# Подключать один раз в процессе задания. Пресет устанавливает trap до старта.
cascade_pids=()

stop_services() {
    local pid
    for pid in "${cascade_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${cascade_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    cascade_pids=()
}

# Порт 0 отдаёт выбор ОС. Для Qdrant ищем в диапазоне от заданного порта.
find_free_port() {
    "$1" - "${2:-0}" "${3:-500}" <<'PY'
import socket
import sys

start, count = map(int, sys.argv[1:])
for port in range(start, min(start + count, 65536)):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            continue
        print(sock.getsockname()[1])
        break
else:
    sys.exit(f"No free port starting at {start}")
PY
}

wait_for_vllm() {
    local pid=$1 log=$2 timeout=$3 probe=$4 interval=5
    if [[ ! $timeout =~ ^[0-9]+$ ]]; then
        echo "Invalid vLLM timeout: $timeout" >&2
        return 1
    fi
    local deadline=$((SECONDS + 10#$timeout))
    [[ $probe == log ]] || interval=10
    while kill -0 "$pid" 2>/dev/null; do
        if [[ $probe != log ]]; then
            if [[ $(curl --noproxy '*' -s --max-time 5 -o /dev/null -w '%{http_code}' "$probe") == 200 ]]; then
                return 0
            fi
        elif grep -q 'Starting vLLM API server' "$log"; then
            return 0
        fi
        if (( SECONDS >= deadline )); then
            echo "vLLM startup timed out (${timeout}s), see $log" >&2
            return 1
        fi
        sleep "$interval"
    done
    echo "vLLM exited during startup, see $log" >&2
    return 1
}

# LOG TIMEOUT log|URL BINARY MODEL [аргументы vllm serve...]
start_vllm() {
    local log=$1 timeout=$2 probe=$3 binary=$4 model=$5
    shift 5
    # Обнуляем до фонового запуска, иначе grep может увидеть прошлый прогон.
    : > "$log" || return 1
    "$binary" serve "$model" --host 127.0.0.1 "$@" >> "$log" 2>&1 &
    local pid=$!
    cascade_pids+=("$pid")
    wait_for_vllm "$pid" "$log" "$timeout" "$probe"
}
