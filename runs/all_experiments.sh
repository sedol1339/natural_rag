#!/usr/bin/env bash
set -euo pipefail

source runs/common.sh

# RAGU, GigaChat и локальный графовый поиск
DATASET_NAME=bl_medium
source engines/ragu/configs/ragu_gigachat_local.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"

# Dense, GigaChat и локальный эмбеддер
DATASET_NAME=bl_medium
source engines/dense/configs/dense_gigachat_512_try2.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"

# FastGraphRAG, GigaChat и локальный эмбеддер
DATASET_NAME=bl_medium
source engines/fast_graphrag/configs/fast_graphrag_gigachat.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
