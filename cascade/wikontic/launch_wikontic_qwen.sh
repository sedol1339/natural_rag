#!/bin/bash
# Пресет: переиндексация graphrag_bench_medical на Qwen2.5-7B-Instruct
# (dynamic, без ответов — ответы считаются локально, см. engines/wikontic/local/README.md).
#
# Запускать голым sbatch, ничего не экспортируя:
#   sbatch cascade/wikontic/launch_wikontic_qwen.sh
#
# Всё, что определяет прогон — датасет, режим, модель, нода — зашито ниже
# (почему это важно — см. комментарий в launch_wikontic_gpt.sh).
#
# Модель: Qwen2.5-7B-Instruct, нода: ngpu06. Ноды разведены из-за
# фиксированного BIG_LLM_PORT и fan-out pkill в базовом скрипте.
#
# Полный набор настроек — в cascade/wikontic/run_universal_wikontic.sh.

#SBATCH --job-name=wikontic_qwen
#SBATCH --partition=a100
#SBATCH --nodelist=ngpu06
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"

export DATASET_NAME=graphrag_bench_medical
export BIG_LLM_MODEL="/userspace/kms/models/Qwen2.5-7B-Instruct"
export BIG_LLM_NAME="Qwen2.5-7B-Instruct"
unset DATASET_PATH RUN_ID QDRANT_STORAGE_ID LIMIT_DOCS
export WIKONTIC_MODE=dynamic WIKONTIC_SCOPE=corpus
export DO_INDEX=1
export DO_ANSWER=0

# Slurm запускает копию скрипта. Задание подаётся из корня репозитория.
here="$(dirname "${BASH_SOURCE[0]}")"
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    here="$SLURM_SUBMIT_DIR/cascade/wikontic"
fi
source "$here/run_universal_wikontic.sh"
