#!/bin/bash
#SBATCH --job-name=gb_lightrag
#SBATCH --partition=a100
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"
#SBATCH --open-mode=append
#SBATCH --nodelist=ngpu07

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/graphbench.sh" || exit 1

# pipmaster проверяет ollama при импорте. На узле нет сети.
export PIP_RETRIES=0 PIP_TIMEOUT=5
graphbench_prepare lightrag gb_lightrag run_lightrag.py
graphbench_llm 0 0.80
graphbench_run --embed_model "$EMBED_MODEL" --mode API
