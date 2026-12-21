#!/usr/bin/env bash
# Из корня репозитория: runs/all_experiments.sh dense_512 [bl_medium]
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ! $1 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]; then
  echo 'Использование: runs/all_experiments.sh CONFIG [DATASET]' >&2
  exit 2
fi
DATASET_NAME=${2:-${DATASET_NAME:-bl_medium}}
python -c 'import sys; from natural_rag.benchmarks import get_benchmark; get_benchmark(sys.argv[1])' "$DATASET_NAME"
shopt -s nullglob
configs=(engines/*/configs/"$1.sh")
shopt -u nullglob
if (( ${#configs[@]} != 1 )); then
  echo "Ожидался один конфиг $1, найдено ${#configs[@]}" >&2
  exit 2
fi

stage() {
  printf '\n=== %s ===\n' "$1"
  if [[ -n ${RUNNER_STATE:-} ]]; then
    printf '%s\n' "$1" > "$RUNNER_STATE/stage.tmp"
    mv "$RUNNER_STATE/stage.tmp" "$RUNNER_STATE/stage"
  fi
}

source runs/common.sh
unset USE_INDEX REPLACE_INDEX INDEX_ONLY
source "${configs[0]}"
[[ $CONFIG_NAME == "$1" ]] || { echo "CONFIG_NAME=$CONFIG_NAME не совпадает с $1" >&2; exit 2; }
dataset_args=(--dataset "$DATASET_NAME" "${DENSE_DATASET_ARGS[@]}" "${AGENT_DATASET_ARGS[@]}")
infer_args=()
case ${configs[0]} in
  engines/shared/configs/agent_*|engines/graph_agent/configs/*|engines/nano_graphrag/configs/nano_graphrag_global.sh) infer_args=(--answer-timeout 2400) ;;
  engines/nocorpus/*) infer_args=(--answer-timeout 300) ;;
esac

start_at=${RUNNER_START_AT:-index}
[[ $start_at == index || $start_at == infer ]] || exit 2
stage "$start_at"
if [[ ${INDEX_ONLY:-0} == 1 && $start_at == infer ]]; then
  echo "У $CONFIG_NAME нет инференса" >&2
  exit 2
fi
source runs/set_paths.sh
if [[ $start_at == infer && ! -f $INDEX_DIR/.done ]]; then
  echo "Нет сохранённого индекса $INDEX_DIR" >&2
  exit 1
fi
# Shared runs only publish their source list during the queue checkpoint.
if [[ $INDEX_MODE == shared && ${RUNNER_INDEX_ONLY:-0} == 1 ]]; then
  exit 0
fi
run_rest_api
if [[ $start_at == infer ]]; then
  echo "Использую готовый индекс $INDEX_DIR"
elif [[ $INDEX_MODE == shared ]]; then
  cat "$OUTPUT_DIR/use_index.txt"
else
  python -m natural_rag_evals index "${dataset_args[@]}" --index-timeout 0 --run-dir "$OUTPUT_DIR"
fi
test -f "$INDEX_DIR/.done"

# В очереди сначала закрываем хранилища и передаём индекс на VPS.
# Прокси оставляет модели загруженными для следующего запуска движка.
if [[ ${INDEX_ONLY:-0} == 1 ]]; then
  stop_rest_api
  exit 0
fi
if [[ ${RUNNER_INDEX_ONLY:-0} == 1 ]]; then
  KEEP_MODELS=1 stop_rest_api
  exit 0
fi
if [[ $start_at != infer ]]; then stage infer; fi
if [[ $INDEX_MODE == replace ]]; then
  KEEP_MODELS=1 stop_rest_api
  use_own_index
  run_rest_api
fi
python -m natural_rag_evals infer "${dataset_args[@]}" --answers "$ANSWERS_DIR" "${infer_args[@]}"
test -f "$ANSWERS_DIR/.done"
stop_rest_api
