#!/usr/bin/env bash
set -euo pipefail

# Окружения и датасет
RAGU_PYTHON=engines/ragu/.venv/bin/python
CLIENT_PYTHON=.venv/bin/python
DATASET_PATH=datasets/bl_tiny

# Модели и API
LLM_MODEL=gigachat-3.1-lightning
LLM_BASE_URL=http://127.0.0.1:8000/v1
RAGU_API_KEY=local-vllm-placeholder
EMBEDDING_MODEL=gte-multilingual-base
EMBEDDING_BASE_URL=http://127.0.0.1:8002/v1
EMBEDDING_DIM=768
EMBED_BATCH_SIZE=32
DECISION_MODEL=''
MAX_COMPLETION_TOKENS=16384
OPENAI_RATE_MIN_DELAY=2
OPENAI_RATE_MAX_SIMULTANEOUS=10

# Индексация, инференс и оценка
INDEX_PARAMS='{"simple_chunk_size":2048,"simple_chunk_overlap":0,"use_llm_summarization":true}'
QUERY_ENGINE=query_plan
QUERY_PARAMS="{\"query_engine\":\"$QUERY_ENGINE\",\"qa_top_k\":20,\"use_chunks\":true,\"use_summary\":false}"
JUDGE_BASE_URL=https://openrouter.ai/api/v1
JUDGE_MODEL=google/gemini-3-flash-preview
JUDGE_CONCURRENCY=1

# Пути артефактов относительно корня репозитория
OUTPUT_DIR="generated/ragu-experiments/$(basename -- "$DATASET_PATH")/gigachat"
INDEX_DIR="$OUTPUT_DIR/index"
LLM_CACHE_DIR="$OUTPUT_DIR/llm_cache"
LLM_DEBUG_CACHE=''
RUN_DIR="$OUTPUT_DIR/$QUERY_ENGINE"
ANSWERS_DIR="$RUN_DIR/answers"
EVAL_RESULTS="$RUN_DIR/eval_results.json"

# Локальный сервер RAGU
RAGU_HOST=127.0.0.1
RAGU_PORT=0 # Свободный порт назначает ОС.
STARTUP_TIMEOUT=60
STARTUP_POLL_INTERVAL=0.1
INDEX_TIMEOUT=14400
ERROR_LOG_LINES=40

# Запуск
if (( $# != 1 )); then
  printf 'Укажите один этап: index, infer или evaluate.\n' >&2
  exit 2
fi
stage=$1
[[ $stage =~ ^(index|infer|evaluate)$ ]] || { printf 'Неизвестный этап: %s\n' "$stage" >&2; exit 2; }

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=.
client=("$CLIENT_PYTHON" -m natural_rag_evals)
data=(--dataset-path "$DATASET_PATH")

if [[ ! -x $CLIENT_PYTHON || ( $stage != evaluate && ! -x $RAGU_PYTHON ) ]]; then
  printf 'Создайте окружения из инструкции engines/ragu/README.md.\n' >&2
  exit 1
fi

if [[ $stage == evaluate ]]; then
  if ! IFS= read -rs -p "Ключ API судьи для $JUDGE_BASE_URL: " judge_key || [[ -z $judge_key ]]; then
    printf '\nТребуется ключ API.\n' >&2
    exit 1
  fi
  printf '\n' >&2
  OPENAI_API_KEY="$judge_key" "${client[@]}" evaluate "${data[@]}" --answers-dir "$ANSWERS_DIR" \
    --base-url "$JUDGE_BASE_URL" --judge-model "$JUDGE_MODEL" --concurrency "$JUDGE_CONCURRENCY" \
    --out "$EVAL_RESULTS"
  exit 0
fi

source natural_rag_evals/bash_scripts/engine_server.sh
init_engine_runtime "$ERROR_LOG_LINES"

OPENAI_API_KEY="$RAGU_API_KEY" "$RAGU_PYTHON" engines/ragu/serve.py \
  --host "$RAGU_HOST" \
  --port "$RAGU_PORT" \
  --port-file "$port_file" \
  --index-dir "$INDEX_DIR" \
  --openai-base-url "$LLM_BASE_URL" \
  --embed-base-url "$EMBEDDING_BASE_URL" \
  --builder-model-name "$LLM_MODEL" \
  --assistant-model-name "$LLM_MODEL" \
  --embedding-model-name "$EMBEDDING_MODEL" \
  --embedding-dim "$EMBEDDING_DIM" \
  --embed-batch-size "$EMBED_BATCH_SIZE" \
  --decision-model-name "$DECISION_MODEL" \
  --openai-rate-min-delay "$OPENAI_RATE_MIN_DELAY" \
  --openai-rate-max-simultaneous "$OPENAI_RATE_MAX_SIMULTANEOUS" \
  --max-completion-tokens "$MAX_COMPLETION_TOKENS" \
  --llm-cache "$LLM_CACHE_DIR" \
  --llm-debug-cache "$LLM_DEBUG_CACHE" \
  >"$server_log" 2>&1 &
server_pid=$!

port=$(wait_for_engine_port "$STARTUP_TIMEOUT" "$STARTUP_POLL_INTERVAL")
url="http://$RAGU_HOST:$port"

"$CLIENT_PYTHON" -m natural_rag_evals.rest_api_rag.check_health "$url" "$INDEX_PARAMS"

if [[ $stage == index ]]; then
  "${client[@]}" index "${data[@]}" --url "$url" \
    --params "$INDEX_PARAMS" --index-timeout "$INDEX_TIMEOUT"
else
  "${client[@]}" infer "${data[@]}" --url "$url" \
    --answers-dir "$ANSWERS_DIR" --params "$QUERY_PARAMS"
fi
