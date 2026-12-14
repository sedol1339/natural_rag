#!/usr/bin/env bash
set -euo pipefail

RAGU_PYTHON=engines/ragu/.venv/bin/python
CLIENT_PYTHON=.venv/bin/python
DATASET_PATH=datasets/bl_tiny
LIMIT_DOCS=0
LIMIT_QUESTIONS=0
STARTUP_TIMEOUT=60
INDEX_TIMEOUT=14400
JUDGE_BASE_URL=https://api.vsellm.ru/v1
JUDGE_MODEL=gemini-3-flash-preview
EMBEDDING_DIM=768
EMBED_BATCH_SIZE=32

profile=$1
variant=$2
shift 2
stage=${1:-all}
case "$stage" in
  -h|--help)
    printf 'Этапы запуска: all, index, infer, evaluate (по умолчанию all).\n'
    exit 0 ;;
  all|index|infer|evaluate) ;;
  *) printf 'Неизвестный этап: %s\n' "$stage" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Укажите один этап: all, index, infer или evaluate.\n' >&2
  exit 2
fi

case "$profile" in
  qwen)
    llm_model=qwen/qwen3-vl-8b-instruct
    embedding_model=/data
    llm_url=https://api.vsellm.ru/v1
    embedding_url=http://127.0.0.1:8080/v1
    ragu_key=
    ;;
  gigachat)
    llm_model=gigachat-3.1-lightning
    embedding_model=gte-multilingual-base
    llm_url=http://127.0.0.1:8000/v1
    embedding_url=http://127.0.0.1:8002/v1
    ragu_key=local-vllm-placeholder
    ;;
  *) printf 'Неизвестный профиль RAGU: %s\n' "$profile" >&2; exit 2 ;;
esac

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=.
output=generated/ragu-experiments/$(basename -- "$DATASET_PATH")/$profile
run_dir=$output/$variant
answers=$run_dir/answers
client=("$CLIENT_PYTHON" -m natural_rag_evals)
data=(--dataset-path "$DATASET_PATH")
index_params='{"simple_chunk_size":2048,"simple_chunk_overlap":0,"use_llm_summarization":true}'
query_params="{\"query_engine\":\"$variant\",\"qa_top_k\":20,\"use_chunks\":true,\"use_summary\":false}"

if [[ ! -x $CLIENT_PYTHON || ( $stage != evaluate && ! -x $RAGU_PYTHON ) ]]; then
  printf 'Создайте окружения из инструкции engines/ragu/README.md.\n' >&2
  exit 1
fi

read_key() {
  local key
  if ! IFS= read -rs -p "$1: " key || [[ -z $key ]]; then
    printf '\nТребуется ключ API.\n' >&2
    return 1
  fi
  printf '\n' >&2
  printf '%s' "$key"
}

if [[ $stage != evaluate && -z $ragu_key ]]; then
  ragu_key=$(read_key "Ключ API для $llm_url")
fi
if [[ $stage == all || $stage == evaluate ]]; then
  if [[ $stage == all && $llm_url == "$JUDGE_BASE_URL" ]]; then
    judge_key=$ragu_key
  else
    judge_key=$(read_key "Ключ API судьи для $JUDGE_BASE_URL")
  fi
fi

if [[ $stage != evaluate ]]; then
  runtime_dir=$(mktemp -d)
  server_pid=
  stop_server() {
    if [[ -n $server_pid ]]; then
      kill "$server_pid" 2>/dev/null || true
      wait "$server_pid" 2>/dev/null || true
      server_pid=
    fi
  }
  cleanup() {
    local status=$?
    stop_server
    if (( status != 0 )); then
      tail -n 40 "$runtime_dir/server.log" >&2
    fi
    rm -rf -- "$runtime_dir"
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  OPENAI_API_KEY="$ragu_key" "$RAGU_PYTHON" engines/ragu/serve.py \
    --host 127.0.0.1 --port 0 --port-file "$runtime_dir/port" --index-dir "$output/index" \
    --openai-base-url "$llm_url" --embed-base-url "$embedding_url" \
    --builder-model-name "$llm_model" --assistant-model-name "$llm_model" \
    --embedding-model-name "$embedding_model" --embedding-dim "$EMBEDDING_DIM" \
    --embed-batch-size "$EMBED_BATCH_SIZE" --decision-model-name '' \
    --openai-rate-min-delay 2 --openai-rate-max-simultaneous 10 \
    --max-completion-tokens 16384 --llm-cache "$output/llm_cache" --llm-debug-cache '' \
    >"$runtime_dir/server.log" 2>&1 &
  server_pid=$!

  deadline=$((SECONDS + STARTUP_TIMEOUT))
  until [[ -f $runtime_dir/port ]] && IFS= read -r port < "$runtime_dir/port"; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
      printf 'Сервер RAGU не запустился.\n' >&2
      exit 1
    fi
    sleep 0.1
  done
  url=http://127.0.0.1:$port

  state=$("$CLIENT_PYTHON" - "$url" "$index_params" <<'PY'
import json
import sys

from natural_rag_evals.rest_api_rag.client import EngineAPIError, EngineClient

try:
    health = EngineClient(sys.argv[1]).health()
    if health["state"] == "ready" and health["params"] != json.loads(sys.argv[2]):
        raise ValueError(f"параметры готового индекса отличаются от ожидаемых: {health['params']}")
except (EngineAPIError, ValueError) as exc:
    sys.exit(str(exc))
print(health["state"])
PY
  )

  if [[ $stage == index || ( $stage == all && $state == empty ) ]]; then
    "${client[@]}" index "${data[@]}" --url "$url" --limit-docs "$LIMIT_DOCS" \
      --params "$index_params" --index-timeout "$INDEX_TIMEOUT"
  fi
  if [[ $stage == all || $stage == infer ]]; then
    "${client[@]}" infer "${data[@]}" --url "$url" --limit-docs "$LIMIT_DOCS" \
      --limit-questions "$LIMIT_QUESTIONS" --answers-dir "$answers" --params "$query_params"
  fi
  stop_server
fi

if [[ $stage == all || $stage == evaluate ]]; then
  OPENAI_API_KEY="$judge_key" "${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" \
    --base-url "$JUDGE_BASE_URL" --judge-model "$JUDGE_MODEL" --concurrency 8 \
    --out "$run_dir/eval_results.json"
fi
