#!/bin/bash
#SBATCH --job-name=wiko_mus_dyn
#SBATCH --partition=a800
#SBATCH --error="logs/musique_wikontic_dynamic.err"
#SBATCH --output="logs/musique_wikontic_dynamic.log"
#SBATCH --open-mode=append

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/wikontic/musique.sh" dynamic 8010
