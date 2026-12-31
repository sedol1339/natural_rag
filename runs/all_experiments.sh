#!/usr/bin/env bash
# From the repository root: runs/all_experiments.sh 'dense' 'Qwen 3.6 35B' [bl_medium]
set -euo pipefail

if (( $# < 2 || $# > 3 )) || [[ ! $1 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.+-]*(\ +[a-zA-Z0-9_.+-]+)*$ ]]; then
  echo 'Usage: runs/all_experiments.sh CONFIG MODEL_PRESET [DATASET]' >&2
  exit 2
fi
DATASET_NAME=${3:-${DATASET_NAME:-bl_medium}}
python -c 'import sys; from natural_rag.datasets.benchmarks import get_benchmark; get_benchmark(sys.argv[1])' "$DATASET_NAME"
shopt -s nullglob
configs=(engines/*/configs/"$1.sh")
shopt -u nullglob
if (( ${#configs[@]} != 1 )); then
  echo "Expected one config matching $1, found ${#configs[@]}" >&2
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
unset WARM_QWEN4_DENSE LLM_PROXY_WARM_ACTIVE
unset USE_INDEX REPLACE_INDEX INDEX_ONLY RESTART_FOR_INFERENCE
INFER_ARGS=()
source "${configs[0]}"
[[ $CONFIG_NAME == "$1" ]] || { echo "CONFIG_NAME=$CONFIG_NAME does not match $1" >&2; exit 2; }
load_model_preset "$2" "${configs[0]}"
dataset_args=(--dataset "$DATASET_NAME" "${DENSE_DATASET_ARGS[@]}" "${AGENT_DATASET_ARGS[@]}")
infer_args=()
case ${configs[0]} in
  engines/shared/configs/agent[BGP]*|engines/shared/configs/longcontext[_\ ]*|engines/graph_agent/configs/*) infer_args=(--answer-timeout 2400) ;;
  engines/nocorpus/*) infer_args=(--answer-timeout 300) ;;
esac
infer_args+=("${INFER_ARGS[@]}")

start_at=${RUNNER_START_AT:-index}
[[ $start_at == index || $start_at == infer ]] || exit 2
stage "$start_at"
if [[ ${INDEX_ONLY:-0} == 1 && $start_at == infer ]]; then
  echo "$CONFIG_NAME does not support inference" >&2
  exit 2
fi
source runs/set_paths.sh
if [[ $start_at == infer && ! -f $INDEX_DIR/.done ]]; then
  echo "No saved index at $INDEX_DIR" >&2
  exit 1
fi
# Shared runs only publish their source list during the queue checkpoint.
if [[ $INDEX_MODE == shared && ( ${RUNNER_INDEX_ONLY:-0} == 1 || ${INDEX_ONLY:-0} == 1 ) ]]; then
  exit 0
fi
if [[ $INDEX_MODE == shared ]]; then
  run_rest_api infer
else
  run_rest_api "$start_at"
fi
if [[ $start_at == infer ]]; then
  echo "Using the completed index at $INDEX_DIR"
elif [[ $INDEX_MODE == shared ]]; then
  cat "$OUTPUT_DIR/use_index.txt"
else
  python -m natural_rag index "${dataset_args[@]}" --index-timeout 0 --run-dir "$OUTPUT_DIR"
fi
test -f "$INDEX_DIR/.done"

# The runner closes the stores and copies the index to the VPS first.
# The proxy keeps models loaded for the next engine start.
if [[ ${INDEX_ONLY:-0} == 1 ]]; then
  stop_rest_api
  exit 0
fi
if [[ ${RUNNER_INDEX_ONLY:-0} == 1 ]]; then
  KEEP_MODELS=1 stop_rest_api
  exit 0
fi
if [[ $start_at != infer ]]; then stage infer; fi
if [[ $INDEX_MODE == replace || ( $INDEX_MODE == own && $start_at == index &&
      ${RESTART_FOR_INFERENCE:-0} == 1 && ${INDEXING_LLM:-} != "${INFERENCE_LLM:-}" ) ]]; then
  KEEP_MODELS=1 stop_rest_api
  use_own_index
  run_rest_api infer
fi
python -m natural_rag infer "${dataset_args[@]}" --answers "$ANSWERS_DIR" "${infer_args[@]}"
test -f "$ANSWERS_DIR/.done"
KEEP_MODELS=${LLM_PROXY_WARM_ACTIVE:-${KEEP_MODELS:-0}} stop_rest_api
