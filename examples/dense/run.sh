#!/usr/bin/env bash
set -euo pipefail

# Аргументы запуска
if (( $# < 1 || $# > 2 )); then
  printf 'bash examples/dense/run.sh {index|infer|evaluate} [tiny|medium|full]\n' >&2
  exit 2
fi
stage=$1
[[ $stage =~ ^(index|infer|evaluate)$ ]] || { printf 'Неизвестный этап: %s\n' "$stage" >&2; exit 2; }
dataset=${2-tiny}
case "$dataset" in
  tiny) default_dataset_path=datasets/bl_tiny ;;
  medium) default_dataset_path=datasets/bl_medium ;;
  full) default_dataset_path=datasets/bl ;;
  *) printf 'Неизвестный датасет «%s». Выберите tiny, medium или full.\n' "$dataset" >&2; exit 2 ;;
esac
DATASET_PATH=${DATASET_PATH:-$default_dataset_path}

# Окружения
DENSE_PYTHON=engines/dense/.venv/bin/python
CLIENT_PYTHON=.venv/bin/python

# Модели и API
LLM_MODEL=gigachat-3.1-lightning
EMBEDDING_MODEL=gte-multilingual-base
MODELS_DIR=${MODELS_DIR:-/userspace/kms/models}
LLM_MODEL_PATH=${LLM_MODEL_PATH:-$MODELS_DIR/$LLM_MODEL}
EMBEDDING_MODEL_PATH=${EMBEDDING_MODEL_PATH:-$MODELS_DIR/$EMBEDDING_MODEL}
LLM_PORT=${LLM_PORT:-8000}
EMBEDDING_PORT=${EMBEDDING_PORT:-8002}
LLM_BASE_URL=http://127.0.0.1:$LLM_PORT/v1
EMBEDDING_BASE_URL=http://127.0.0.1:$EMBEDDING_PORT/v1

# Локальные серверы vLLM
VLLM_BIN=${VLLM_BIN:-vllm}
VLLM_STARTUP_TIMEOUT=${VLLM_STARTUP_TIMEOUT:-2700}
LLM_GPUS=${LLM_GPUS-${CUDA_VISIBLE_DEVICES-0}}
EMBEDDING_GPUS=${EMBEDDING_GPUS-${CUDA_VISIBLE_DEVICES-0}}
LLM_TENSOR_PARALLEL=${LLM_TENSOR_PARALLEL:-1}
LLM_GPU_MEMORY_UTILIZATION=${LLM_GPU_MEMORY_UTILIZATION:-0.65}
EMBEDDING_GPU_MEMORY_UTILIZATION=${EMBEDDING_GPU_MEMORY_UTILIZATION:-0.2}

# Индексация, инференс и оценка
INDEX_PARAMS='{}'
QUERY_PARAMS='{"top_k":10}'
JUDGE_BASE_URL=https://openrouter.ai/api/v1
JUDGE_MODEL=google/gemini-3-flash-preview
JUDGE_CONCURRENCY=1

# Пути артефактов относительно корня репозитория
OUTPUT_DIR=${OUTPUT_DIR:-generated/dense-experiments/$(basename -- "$DATASET_PATH")/gigachat}
INDEX_DIR=${INDEX_DIR:-$OUTPUT_DIR/index}
ANSWERS_DIR=${ANSWERS_DIR:-$OUTPUT_DIR/answers}
EVAL_RESULTS=${EVAL_RESULTS:-$OUTPUT_DIR/eval_results.json}

# Локальный сервер Dense
DENSE_HOST=127.0.0.1
DENSE_PORT=0 # Свободный порт назначает ОС.
STARTUP_TIMEOUT=60
STARTUP_POLL_INTERVAL=0.1
INDEX_TIMEOUT=14400
INFER_TIMEOUT=${INFER_TIMEOUT:-300}
ERROR_LOG_LINES=40

# Запуск
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=.
client=("$CLIENT_PYTHON" -m natural_rag_evals)
data=(--dataset-path "$DATASET_PATH")

if [[ ! -x $CLIENT_PYTHON || ( $stage != evaluate && ! -x $DENSE_PYTHON ) ]]; then
  printf 'Создайте окружения из инструкции engines/dense/README.md.\n' >&2
  exit 1
fi

if [[ $stage == evaluate ]]; then
  judge_key=${OPENROUTER_KEY:-}
  if [[ -z $judge_key ]]; then
    if ! IFS= read -rs -p "Ключ API судьи для $JUDGE_BASE_URL: " judge_key || [[ -z $judge_key ]]; then
      printf '\nТребуется ключ API.\n' >&2
      exit 1
    fi
    printf '\n' >&2
  fi
  OPENAI_API_KEY="$judge_key" "${client[@]}" evaluate "${data[@]}" --answers-dir "$ANSWERS_DIR" \
    --require-complete --base-url "$JUDGE_BASE_URL" --judge-model "$JUDGE_MODEL" --concurrency "$JUDGE_CONCURRENCY" \
    --out "$EVAL_RESULTS"
  exit 0
fi

if [[ $stage == infer ]]; then
  if [[ -e $INDEX_DIR/index.tmp || ! -s $INDEX_DIR/index/manifest.json ]]; then
    printf 'Индекс в %s не готов. Сначала завершите индексацию.\n' "$INDEX_DIR" >&2
    exit 1
  fi
  if [[ ! $INFER_TIMEOUT =~ ^[1-9][0-9]{0,8}$ ]]; then
    printf 'INFER_TIMEOUT должен задавать положительное число секунд.\n' >&2
    exit 2
  fi
fi

for command_name in "$VLLM_BIN" curl setsid; do
  if ! command -v "$command_name" >/dev/null; then
    printf 'Команда %s не найдена. См. engines/dense/README.md.\n' "$command_name" >&2
    exit 1
  fi
done
for model_path in "$LLM_MODEL_PATH" "$EMBEDDING_MODEL_PATH"; do
  if [[ ! -d $model_path ]]; then
    printf 'Каталог модели не найден: %s\n' "$model_path" >&2
    exit 1
  fi
done
if [[ ! $VLLM_STARTUP_TIMEOUT =~ ^[1-9][0-9]{0,8}$ ]]; then
  printf 'VLLM_STARTUP_TIMEOUT должен задавать положительное число секунд.\n' >&2
  exit 2
fi
for port in "$LLM_PORT" "$EMBEDDING_PORT"; do
  if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    printf 'Некорректный порт vLLM: %s\n' "$port" >&2
    exit 2
  fi
done
if [[ $LLM_PORT == "$EMBEDDING_PORT" ]]; then
  printf 'Для LLM и эмбеддера задайте разные порты.\n' >&2
  exit 2
fi

DENSE_API_KEY=$("$CLIENT_PYTHON" -c 'import secrets; print(secrets.token_hex(16))')
source natural_rag_evals/bash_scripts/engine_server.sh
init_engine_runtime "$ERROR_LOG_LINES"

vllm_pids=()
task_pid=

cleanup() {
  local status=$1 pid log deadline infer_error=
  if [[ -n $task_pid ]]; then
    kill "$task_pid" 2>/dev/null || true
    wait "$task_pid" 2>/dev/null || true
  fi
  for pid in "${vllm_pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  deadline=$((SECONDS + 10))
  for pid in "${vllm_pids[@]}"; do
    while kill -0 -- "-$pid" 2>/dev/null && (( SECONDS < deadline )); do
      sleep 0.1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  if (( status != 0 )); then
    for log in "$runtime_dir"/vllm-*.log; do
      [[ -f $log ]] || continue
      printf '\nПоследние строки %s\n' "${log##*/}" >&2
      tail -n "$ERROR_LOG_LINES" "$log" >&2 || true
    done
    if [[ -s $runtime_dir/infer.log ]]; then
      infer_error=$(tail -n "$ERROR_LOG_LINES" "$runtime_dir/infer.log")
    fi
  fi
  cleanup_engine_runtime "$status" || true
  if [[ -n $infer_error ]]; then
    printf '\n%s\n' "$infer_error" >&2
  fi
  return "$status"
}
trap 'cleanup "$?"' EXIT

start_vllm() {
  local model=$1 model_path=$2 port=$3 gpus=$4
  shift 4
  local pid deadline=$((SECONDS + VLLM_STARTUP_TIMEOUT))
  printf 'Запуск vLLM для %s на порту %s…\n' "$model" "$port" >&2
  # Отдельная группа позволяет завершить и дочерние процессы vLLM.
  CUDA_VISIBLE_DEVICES="$gpus" setsid "$VLLM_BIN" serve "$model_path" \
    --host 127.0.0.1 --port "$port" --served-model-name "$model" \
    --api-key "$DENSE_API_KEY" "$@" >"$runtime_dir/vllm-$model.log" 2>&1 &
  pid=$!
  vllm_pids+=("$pid")
  while kill -0 "$pid" 2>/dev/null; do
    if curl --noproxy '*' -fs --max-time 2 -o /dev/null \
      -H "Authorization: Bearer $DENSE_API_KEY" "http://127.0.0.1:$port/v1/models"; then
      return 0
    fi
    (( SECONDS < deadline )) || break
    sleep 1
  done
  printf 'vLLM для %s не запустился на порту %s.\n' "$model" "$port" >&2
  return 1
}

run_and_wait() {
  local status=0
  "$@" &
  task_pid=$!
  wait "$task_pid" || status=$?
  task_pid=
  return "$status"
}

# Без job control процесс setsid сохраняет PID при переходе в новую группу.
set +m
start_vllm "$LLM_MODEL" "$LLM_MODEL_PATH" "$LLM_PORT" "$LLM_GPUS" \
  --gpu-memory-utilization "$LLM_GPU_MEMORY_UTILIZATION" \
  --max-model-len 32768 --tensor-parallel-size "$LLM_TENSOR_PARALLEL"
start_vllm "$EMBEDDING_MODEL" "$EMBEDDING_MODEL_PATH" "$EMBEDDING_PORT" "$EMBEDDING_GPUS" \
  --gpu-memory-utilization "$EMBEDDING_GPU_MEMORY_UTILIZATION" \
  --hf-overrides '{"architectures":["GteNewModel"]}' --trust-remote-code

start_dense() {
  "$DENSE_PYTHON" engines/dense/serve.py \
    --host "$DENSE_HOST" \
    --port "$DENSE_PORT" \
    --port-file "$port_file" \
    --index-dir "$INDEX_DIR" \
    --openai-base-url "$LLM_BASE_URL" \
    --openai-api-key "$DENSE_API_KEY" \
    --answer-model "$LLM_MODEL" \
    --embed-base-url "$EMBEDDING_BASE_URL" \
    --embed-api-key "$DENSE_API_KEY" \
    --embed-model "$EMBEDDING_MODEL" \
    >>"$server_log" 2>&1 &
  server_pid=$!
}

start_dense
run_and_wait wait_for_engine_port "$STARTUP_TIMEOUT" "$STARTUP_POLL_INTERVAL" >/dev/null
IFS= read -r port < "$port_file"
url="http://$DENSE_HOST:$port"

if [[ $stage == index ]]; then
  run_and_wait "$CLIENT_PYTHON" -m natural_rag_evals.rest_api_rag.check_health "$url" "$INDEX_PARAMS"
  run_and_wait "${client[@]}" index "${data[@]}" --url "$url" \
    --params "$INDEX_PARAMS" --index-timeout "$INDEX_TIMEOUT"
else
  run_and_wait "$CLIENT_PYTHON" -m natural_rag_evals.rest_api_rag.check_health "$url" "$INDEX_PARAMS" --require-ready
  run_and_wait "${client[@]}" infer "${data[@]}" --url "$url" \
    --answers-dir "$ANSWERS_DIR" --params "$QUERY_PARAMS" \
    --answer-timeout "$INFER_TIMEOUT" 2>"$runtime_dir/infer.log"
fi
