#!/usr/bin/env bash
set -euo pipefail

source runs/common.sh

# RAGU, GigaChat и локальный графовый поиск
DATASET_NAME=bl_medium
source engines/ragu/configs/ragu_gigachat_local.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 14400
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout "${INFER_TIMEOUT:-300}"
stop_rest_api
OPENAI_API_KEY=${OPENROUTER_KEY:?Укажите ключ судьи в OPENROUTER_KEY} \
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
