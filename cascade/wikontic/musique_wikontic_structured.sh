#!/bin/bash
#SBATCH --job-name=wiko_mus_str
#SBATCH --partition=a800
#SBATCH --error="logs/musique_wikontic_structured.err"
#SBATCH --output="logs/musique_wikontic_structured.log"
#SBATCH --open-mode=append

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/wikontic/musique.sh" structured 8000
