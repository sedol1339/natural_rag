#!/bin/bash
# Пресет: переиндексация graphrag_bench_medical на gpt-oss-20b (dynamic, без
# ответов — ответы считаются локально, см. engines/wikontic/local/README.md).
#
# Запускать голым sbatch, ничего не экспортируя:
#   sbatch cascade/wikontic/launch_wikontic_gpt.sh
#
# Всё, что определяет прогон — датасет, режим, модель, нода — зашито ниже.
# Забытый export в сессии раньше означал musique/structured вместо нужного —
# молча, без единой ошибки (выяснялось через сутки по содержимому generated/).
#
# Модель: gpt-oss-20b, нода: ngpu07. Ноды разведены из-за фиксированного BIG_LLM_PORT.
#
# Полный набор настроек — в cascade/wikontic/run_universal_wikontic.sh.

#SBATCH --job-name=wikontic_gpt
#SBATCH --partition=a100
#SBATCH --nodelist=ngpu07
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"

export DATASET_NAME=graphrag_bench_medical
export BIG_LLM_MODEL="/userspace/kms/models/gpt-oss-20b"
export BIG_LLM_NAME="gpt-oss-20b"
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
