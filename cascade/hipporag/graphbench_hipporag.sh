#!/bin/bash
#SBATCH --job-name=gb_hippo
#SBATCH --partition=a100
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"
#SBATCH --open-mode=append
#SBATCH --nodelist=ngpu06

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/graphbench.sh" || exit 1

# Нужен форк HippoRAG 2 из bond005 для совместимости с бенчмарком.
graphbench_prepare hipporag gb_hippo run_hipporag2.py
graphbench_llm 0 0.80
graphbench_run --embed_model_path "$EMBED_MODEL" --mode API
