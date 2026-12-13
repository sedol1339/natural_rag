#!/bin/bash
#SBATCH --job-name=fast_graphrag_cli
#SBATCH --partition=a100
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"
#SBATCH --open-mode=append

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/cli_with_judge.sh" fast_graphrag engines/fast_graphrag/fast_graphrag_run.py
