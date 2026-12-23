#!/usr/bin/env bash
# Runs in a single worker on the VPS and requires neither a GPU nor Docker.
set -euo pipefail
DATASET_NAME=$1
export LLM_PROXY_PORT=8111
source runs/common.sh
source "engines/$2/configs/$3.sh"
[[ $CONFIG_NAME == "$3" ]]
OUTPUT_DIR=$4
test -f "$OUTPUT_DIR/answers/.done"
trap 'stop_models' EXIT
source runs/serve_judge.sh
python -m natural_rag evaluate --dataset "$DATASET_NAME" \
    "${DENSE_DATASET_ARGS[@]}" "${AGENT_DATASET_ARGS[@]}" \
    --answers "$OUTPUT_DIR/answers" --out "$OUTPUT_DIR/evals" "${JUDGE_ARGS[@]}"
test -f "$OUTPUT_DIR/evals/.done"
