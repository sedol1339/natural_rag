# Local Capture starts after the REST socket has been opened. eBPF also
# redirects sockets created for listening, even though it only captures egress.
prepare_request_logging() {
  local default_bin=~/.local/bin/mitmdump
  request_log_bin=${MITMDUMP_BIN:-mitmdump}
  if [[ ! -v MITMDUMP_BIN && -x $default_bin ]]; then
    request_log_bin=$default_bin
  fi
  command -v "$request_log_bin" >/dev/null || {
    printf 'Нужен mitmdump с поддержкой Local Capture (MITMDUMP_BIN).\n' >&2
    return 1
  }
  if [[ ! -c /dev/net/tun ]]; then
    printf 'Для Local Capture нужен /dev/net/tun на хосте Docker.\n' >&2
    return 1
  fi

  request_log_root=${index_dir%/*}
  request_log_ca=$runtime_dir/mitmproxy
  (
    umask 077
    mkdir -p -- "$request_log_ca" "$request_log_root"/requests_{index,infer}/raw || exit
    # Prepare the CA before creating the container so its bundle can be mounted read-only.
    openssl req -x509 -newkey rsa:2048 -noenc -days 7 -subj '/CN=natural-rag request logging' \
      -addext 'basicConstraints=critical,CA:TRUE' -addext 'keyUsage=critical,keyCertSign,cRLSign' \
      -keyout "$request_log_ca/key.pem" -out "$request_log_ca/mitmproxy-ca-cert.pem" \
      >"$runtime_dir/mitmdump.log" 2>&1 || exit
    cat "$request_log_ca/key.pem" "$request_log_ca/mitmproxy-ca-cert.pem" >"$request_log_ca/mitmproxy-ca.pem" || exit
    rm -- "$request_log_ca/key.pem"
  ) || {
    printf 'Не удалось подготовить каталоги и CA для записи запросов.\n' >&2
    return 1
  }
}

start_request_logging() {
  local pid deadline=$((SECONDS + 30)) proxy_path=$PATH sudo_bin probe
  pid=$(docker inspect --format '{{.State.Pid}}' "$engine_container") || return
  if [[ ! $pid =~ ^[1-9][0-9]*$ ]]; then
    printf 'Не удалось определить PID движка для Local Capture.\n' >&2
    return 1
  fi

  # sudo-rs writes a warning for mitmproxy's --preserve-env. Its redirector
  # reports sudo's stderr as a startup error. Scope sudo.ws to this process.
  if (( EUID != 0 )); then
    sudo_bin=$(command -v sudo) || { printf 'Для Local Capture нужен sudo.\n' >&2; return 1; }
    if [[ -x /usr/bin/sudo.ws && $("$sudo_bin" --version 2>/dev/null) == sudo-rs* ]]; then
      mkdir -- "$runtime_dir/bin" || return
      ln -s /usr/bin/sudo.ws "$runtime_dir/bin/sudo" || return
      proxy_path=$runtime_dir/bin:$PATH
    fi
  fi

  # The addon running hook can fire before the redirector applies its PID filter.
  # Verify an intercepted loopback request before allowing either experiment phase.
  probe=$(python -c 'from uuid import uuid4; print(uuid4().hex)') || return
  python - "$ENGINE_PORT" "$probe" "$runtime_dir/request-logging.ready" <<'PY' &
import http.client
import sys
import time
from pathlib import Path

port, token, ready = sys.argv[1:]
while True:
    connection = http.client.HTTPConnection("127.0.0.1", int(port), timeout=1)
    try:
        connection.request("GET", f"/__natural_rag_capture_probe/{token}")
        if connection.getresponse().read() == token.encode():
            Path(ready).touch()
            break
    except (OSError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    time.sleep(0.1)
# Keep the probe's PID reserved until the matching proxy has stopped.
while True:
    time.sleep(60)
PY
  request_log_probe_pid=$!
  local ports
  local capture_ports=("$ENGINE_PORT" "${vllm_ports[@]}")
  ports=$(IFS='|'; printf '%s' "${capture_ports[*]}")
  PATH="$proxy_path" RAG_REQUEST_LOG_RUNTIME="$runtime_dir" \
    RAG_REQUEST_LOG_ROOT="$request_log_root" RAG_MODEL_PORTS="${vllm_ports[*]}" \
    RAG_REQUEST_LOG_PROBE="$probe" OPENROUTER_PROXY="${OPENROUTER_PROXY:-}" \
    "$request_log_bin" --mode "local:$pid,$request_log_probe_pid" --set "confdir=$request_log_ca" \
      --allow-hosts "^openrouter\.ai:[0-9]+$" --allow-hosts "^(127\.0\.0\.1|localhost|::1):($ports)$" \
      --set connection_strategy=lazy --set upstream_cert=false --set flow_detail=0 \
      -s runs/log_model_requests.py </dev/null >"$runtime_dir/mitmdump.log" 2>&1 &
  request_log_pid=$!
  while kill -0 "$request_log_pid" "$request_log_probe_pid" 2>/dev/null && (( SECONDS < deadline )); do
    if [[ -f $runtime_dir/request-logging.ready ]]; then
      printf 'HTTP-логи моделей в %s/requests_{index,infer}/raw/\n' "$request_log_root" >&2
      return 0
    fi
    sleep 0.1
  done
  printf 'Local Capture для PID %s не запустился. Проверьте права sudo и поддержку eBPF.\n' "$pid" >&2
  return 1
}

run_model_phase() {
  local phase=$1 status=0
  shift
  if [[ ${RAG_LOG_REQUESTS:-0} == 1 ]]; then
    if [[ -z ${request_log_pid:-} ]] || ! kill -0 "$request_log_pid" 2>/dev/null; then
      printf 'Local Capture не запущен.\n' >&2
      return 1
    fi
    printf '%s\n' "$phase" >"$runtime_dir/request-phase.tmp" || return
    mv -f -- "$runtime_dir/request-phase.tmp" "$runtime_dir/request-phase" || return
  fi
  python -m natural_rag_evals "$phase" "$@" || status=$?
  if [[ ${RAG_LOG_REQUESTS:-0} == 1 ]]; then
    rm -f -- "$runtime_dir/request-phase" || return
    if ! kill -0 "$request_log_pid" 2>/dev/null || [[ -f $runtime_dir/request-logging.failed ]]; then
      printf 'Ошибка при записи HTTP-логов моделей.\n' >&2
      return 1
    fi
  fi
  return "$status"
}

stop_request_logging() {
  if [[ -n ${request_log_pid:-} ]]; then
    kill -TERM "$request_log_pid" 2>/dev/null || true
    wait "$request_log_pid" 2>/dev/null || true
    request_log_pid=
  fi
  if [[ -n ${request_log_probe_pid:-} ]]; then
    kill -TERM "$request_log_probe_pid" 2>/dev/null || true
    wait "$request_log_probe_pid" 2>/dev/null || true
    request_log_probe_pid=
  fi
  if (( $1 != 0 )) && [[ -f $runtime_dir/mitmdump.log ]]; then
    tail -n "$engine_error_log_lines" "$runtime_dir/mitmdump.log" >&2 || true
  fi
  rm -rf -- "${runtime_dir:?}/mitmproxy"
}
