#!/usr/bin/env bash
# Compatibility entry point for inference followed by paid evaluation.
set -euo pipefail
dataset=${2:-${DATASET_NAME:-bl_medium}}
bash runs/all_experiments.sh reference_answer "${1:?Specify None for reference_answer}" "$dataset"
bash runs/runner/evaluate.sh "$dataset" nocorpus None/reference_answer \
    "generated/$dataset/None/reference_answer" "${3:-}"
