#!/bin/bash
#SBATCH --job-name=lightrag_cli
#SBATCH --partition=a100
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"
#SBATCH --open-mode=append

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/cli_with_judge.sh" lightrag engines/lightrag/lightrag_run.py
