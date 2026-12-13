#!/bin/bash

# ============================================================
# Универсальный скрипт ОЦЕНКИ ответов (любой движок).
# Читает уже сгенерированные answers/<i>.txt и считает EM / F1 /
# accuracy по LLM-судье, а также готовит вход для GraphRAG-Benchmark.
# ============================================================

#SBATCH --job-name=eval_rag
#SBATCH --partition=a800
#SBATCH --error="/userspace/sse/natural_rag/logs/eval_universal.err"
#SBATCH --output="/userspace/sse/natural_rag/logs/eval_universal.log"
#SBATCH --open-mode=append

# Токен ЛОКАЛЬНЫХ vLLM-серверов, которые этот же скрипт поднимает ниже.
# Это не секрет: он только авторизует запросы к localhost-эндпоинтам джобы.
VLLM_SERVE_TOKEN="${VLLM_SERVE_TOKEN:-local-vllm-placeholder}"

# ---------------- НАСТРОЙКИ (МЕНЯЙТЕ ЗДЕСЬ) ------------------
RAG_ENGINE="wikontic"                 # wikontic | ragu  (только для путей)
DATASET_NAME="musique"
INDEX_MODEL="gigachat-3.1-lightning"  # тот же --index-model, что при генерации
# Имя каталога в generated/. Пусто -> ${RAG_ENGINE}_${DATASET_NAME}.
# У выделенных скриптов musique_wikontic_* оно равно их RUN_ID, например
# "wikontic_musique_structured" или "wikontic_musique_dynamic".
OUTPUT_DIR_NAME=""

JUDGE_MODEL="/userspace/kms/models/LLMs/Qwen2.5-14B-Instruct"
JUDGE_MODEL_NAME="Qwen2.5-14B-Instruct"
JUDGE_PORT=8200
JUDGE_GPUS=0

BUILD_GRAPHRAG_BENCH_INPUT=1          # 1 = собрать graphrag_bench_input.json
# --------------------------------------------------------------

set -o pipefail

project_root="${PROJECT_ROOT:-/userspace/sse/natural_rag}"
source "$project_root/cascade/job.sh" || exit 1
cascade_environment
eval_conda_env="lightrag"             # судья не зависит от движка

RUN_ID="eval_${RAG_ENGINE}_${DATASET_NAME}_${INDEX_MODEL}"
logs_dir="${project_root}/logs/${RUN_ID}"
cache_root="$HOME/cache/${RUN_ID}"
eval_cache_dir="${cache_root}/judge"
mkdir -p "${logs_dir}" "${eval_cache_dir}"

log_file="${logs_dir}/eval.log"
JUDGE_LOG="${logs_dir}/vllm_judge.log"

DATASET_PATH="${project_root}/datasets/${DATASET_NAME}"
OUTPUT_DIR="${project_root}/generated/${OUTPUT_DIR_NAME:-${RAG_ENGINE}_${DATASET_NAME}}"

echo "=== Evaluation job started at $(date) ===" | tee -a "${log_file}"
echo "RUN_ID: ${RUN_ID}" | tee -a "${log_file}"

cascade_activate "${eval_conda_env}" || exit 1

source "$project_root/cascade/services.sh" || exit 1
trap stop_services EXIT

nvidia-smi >> "${log_file}"

cascade_cache "$cache_root"
mkdir -p "${FLASHINFER_WORKSPACE_DIR}" "${VLLM_CACHE_DIR}" "${TORCH_HOME}" "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${PIP_CACHE_DIR}"

cd "${project_root}" || exit 1

# ---------- ЭТАП 1: Вход для GraphRAG-Benchmark ----------
if [ "${BUILD_GRAPHRAG_BENCH_INPUT}" = "1" ]; then
    echo "=== Building GraphRAG-Benchmark input JSON ===" | tee -a "${log_file}"
    "$phase_python" natural_rag_evals/evaluation/build_graphrag_bench_input.py \
        --dataset-path "${DATASET_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
        --index-model "${INDEX_MODEL}" \
        --skip-missing >> "${log_file}" 2>&1 || true
fi

# ---------- ЭТАП 2: Судья ----------
echo "=== Starting vLLM judge server (${JUDGE_MODEL_NAME}) ===" | tee -a "${log_file}"
CUDA_VISIBLE_DEVICES=${JUDGE_GPUS} start_vllm "${JUDGE_LOG}" "${VLLM_WAIT_TIMEOUT:-2700}" log \
    vllm "${JUDGE_MODEL}" \
    --download-dir "${eval_cache_dir}" \
    --api-key "${VLLM_SERVE_TOKEN}" \
    --gpu-memory-utilization 0.8 \
    --max-model-len 8192 \
    --served-model-name "${JUDGE_MODEL_NAME}" \
    --port "${JUDGE_PORT}" || exit 1

export OPENAI_BASE_URL="http://localhost:${JUDGE_PORT}/v1"
export OPENAI_API_KEY="${VLLM_SERVE_TOKEN}"
export JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME}"

# ---------- ЭТАП 3: Оценка ----------
echo "=== Starting evaluation ===" | tee -a "${log_file}"
"$phase_python" natural_rag_evals/evaluation/judge_answers.py \
    --dataset-path "${DATASET_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --index-model "${INDEX_MODEL}" \
    --judge-model "${JUDGE_MODEL_NAME}" >> "${log_file}" 2>&1
status=$?
echo "=== Evaluation finished (exit ${status}) ===" | tee -a "${log_file}"

echo "=== Job finished at $(date) ===" | tee -a "${log_file}"
exit ${status}
