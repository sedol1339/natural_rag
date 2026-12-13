#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

dataset=${DATASET_PATH:-datasets/bl_tiny}
run=${OUTPUT_DIR:-generated/wikontic-per-sample-01}
params_dir="$run/per_sample_params"
answer_params='{"hop_depth":1,"short_answers":true}'
python engines/wikontic/prepare_per_sample.py \
  --dataset-path "$dataset" --output-dir "$params_dir" \
  --per-sample-docs "${WIKONTIC_PER_SAMPLE_DOCS:-20}" \
  --mode "${WIKONTIC_MODE:-dynamic}" --language "${WIKONTIC_LANGUAGE:-en}"

client=(python -m natural_rag_evals)
data=(--dataset-path "$dataset" --output-dir "$run")
api=(--url "${WIKONTIC_URL:-http://127.0.0.1:8080}")

"${client[@]}" index "${data[@]}" "${api[@]}" --params-file "$params_dir/index_params.json"
"${client[@]}" infer "${data[@]}" "${api[@]}" --startup-timeout 120 \
  --params "${WIKONTIC_ANSWER_PARAMS:-$answer_params}" \
  --question-params "$params_dir/question_params.json"
"${client[@]}" evaluate "${data[@]}" --no-judge
