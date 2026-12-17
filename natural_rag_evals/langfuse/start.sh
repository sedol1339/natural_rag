#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
env_file="$script_dir/.env"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

usage() {
    cat <<'HELP'
Использование:
  start.sh [--convert-only] PATH [PATH ...]
  start.sh --stop

PATH — каталог прогона или папка requests_index / requests_infer.
После импорта сервис работает до нажатия Ctrl+C.
--convert-only раскладывает файлы и сохраняет OTLP JSON без запуска Docker.
--stop останавливает локальный Langfuse с сохранением данных.
HELP
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --convert-only)
        shift
        exec python3 -m natural_rag_evals.langfuse.import_requests -- "$@"
        ;;
    "") usage >&2; exit 2 ;;
esac

compose=(docker compose --env-file "$env_file" -f "$script_dir/compose.yaml")
if [[ "$1" == --stop ]]; then
    [[ $# -eq 1 ]] || { usage >&2; exit 2; }
    if [[ -f "$env_file" ]]; then
        "${compose[@]}" stop
    fi
    exit 0
fi

# Convert before Docker startup so the artifacts are available even if it fails.
python3 -m natural_rag_evals.langfuse.import_requests -- "$@"

if [[ ! -f "$env_file" ]]; then
    staging="$(mktemp "$script_dir/.env.XXXXXX")"
    trap 'rm -f -- "$staging"' EXIT
    {
        for setting in DB_PASSWORD CLICKHOUSE_PASSWORD REDIS_PASSWORD S3_PASSWORD \
            SALT ENCRYPTION_KEY AUTH_SECRET UI_PASSWORD; do
            secret="$(openssl rand -hex 32)"
            printf 'NR_LANGFUSE_%s=%s\n' "$setting" "$secret"
        done
        public_key="$(openssl rand -hex 16)"
        secret_key="$(openssl rand -hex 32)"
        printf 'NR_LANGFUSE_PUBLIC_KEY=pk-lf-%s\n' "$public_key"
        printf 'NR_LANGFUSE_SECRET_KEY=sk-lf-%s\n' "$secret_key"
    } > "$staging"
    ln "$staging" "$env_file" || [[ -f "$env_file" ]]
    rm -f -- "$staging"
    trap - EXIT
fi

# Keep the endpoint and keys used by Python consistent with Compose.
set -a
source "$env_file"
set +a
export NR_LANGFUSE_PORT="${NR_LANGFUSE_PORT:-3000}"

url="${NR_LANGFUSE_PUBLIC_URL:-http://127.0.0.1:$NR_LANGFUSE_PORT}"
printf 'Langfuse: %s\n' "$url"
printf 'Вход: viewer@natural-rag.local. Пароль NR_LANGFUSE_UI_PASSWORD в %s\n' "$env_file"

logs_pid=
stop_langfuse() {
    trap '' INT TERM
    if [[ -n "$logs_pid" ]]; then
        kill "$logs_pid" 2>/dev/null || true
        wait "$logs_pid" 2>/dev/null || true
    fi
    "${compose[@]}" stop
}
trap stop_langfuse EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"${compose[@]}" up -d --wait --wait-timeout 180
python3 -m natural_rag_evals.langfuse.import_requests --upload -- "$@"
printf 'Проект: %s/project/natural-rag-requests/traces\n' "$url"
printf 'Для остановки Langfuse нажмите Ctrl+C.\n'
"${compose[@]}" logs --follow --tail 0 &
logs_pid=$!
wait "$logs_pid"
