#!/usr/bin/env bash
# Runs in a single worker on the VPS and requires neither a GPU nor Docker.
set -euo pipefail
DATASET_NAME=$1
export LLM_PROXY_PORT=${RUNNER_JUDGE_PROXY_PORT:-8111}
source runs/common.sh
config=engines/$2/configs/${3#*/}.sh
source "$config"
[[ $CONFIG_NAME == "${3#*/}" ]]
load_model_preset "${3%/*}" "$config"
OUTPUT_DIR=$4
test -f "$OUTPUT_DIR/answers/.done"
trap 'stop_models' EXIT
JUDGE_PRESET=${5:-}
source runs/serve_judge.sh
python -m natural_rag evaluate --dataset "$DATASET_NAME" \
    "${DENSE_DATASET_ARGS[@]}" "${AGENT_DATASET_ARGS[@]}" \
    --answers "$OUTPUT_DIR/answers" --out "$OUTPUT_DIR/evals" "${JUDGE_ARGS[@]}"
test -f "$OUTPUT_DIR/evals/$JUDGE_PRESET/.done"
