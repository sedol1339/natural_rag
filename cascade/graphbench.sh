#!/bin/bash
# bond005/GraphRAG-Benchmark читает Datasets относительно своего корня.
# Пресет выбирает раннер и способ подключения эмбеддера.
graphbench_prepare() {
    ENGINE=$1
    conda_env=${CONDA_ENV:-$2}
    harness="Examples/$3"
    VLLM_SERVE_TOKEN="${VLLM_SERVE_TOKEN:-local-vllm-placeholder}"

    # ---------------- НАСТРОЙКИ ------------------
    SUBSET="${SUBSET:-medical}"
    PHASE="${PHASE:-index}"                        # index | query | all
    SAMPLE="${SAMPLE:-0}"                          # >0 — смоук на N вопросах

    # Индексная модель одна на все три движка — иначе сравнивать нечего.
    BIG_LLM_MODEL="${BIG_LLM_MODEL:-/userspace/kms/models/gpt-oss-20b}"
    BIG_LLM_NAME="${BIG_LLM_NAME:-gpt-oss-20b}"
    BIG_LLM_PORT="${BIG_LLM_PORT:-8000}"

    # Эмбеддер у ВСЕХ систем один — так в статье: «All systems use
    # bge-large-en-v1.5 for embeddings ... only the graph-construction LLM varies»
    # (подпись к таблице 1). Дефолты раннеров тут не годятся: там остатки от авторов
    # апстрима, вплоть до чужого домашнего пути к contriever.
    EMBED_MODEL="${EMBED_MODEL:-/userspace/sse/models/bge-large-en-v1.5}"
    EMBED_SIZE="${EMBED_SIZE:-1024}"

    RETRIEVE_TOPK="${RETRIEVE_TOPK:-5}"

    RUN_ID="${RUN_ID:-graphbench_${SUBSET}_${ENGINE}_${BIG_LLM_NAME}}"
    # ---------------------------------------------

    set -o pipefail

    graphbench_root="${GRAPHBENCH_ROOT:-/userspace/sse/GraphRAG-Benchmark}"
    source "$project_root/cascade/job.sh" || exit 1
    cascade_environment

    # Индекс и результаты движка живут рядом с бенчмарком, а наш замер — в
    # generated/, чтобы index_stats.py видел его вместе с остальными прогонами.
    BASE_DIR="${BASE_DIR:-/userspace/sse/graphbench_work/${ENGINE}}"
    RESULTS_DIR="${RESULTS_DIR:-/userspace/sse/graphbench_results/${ENGINE}}"
    TIMING_DIR="${project_root}/generated/${RUN_ID}"

    logs_dir="${project_root}/logs/${RUN_ID}"
    cache_root="$HOME/cache/${RUN_ID}"
    mkdir -p "${logs_dir}" "${cache_root}" "${BASE_DIR}" "${RESULTS_DIR}" "${TIMING_DIR}"

    log_file="${logs_dir}/main.log"
    BIG_LLM_LOG="${logs_dir}/vllm_llm.log"

    # Недостроенный индекс перезапуск не чинит: проверка *_index_exists видит
    # каталог и считает работу сделанной. FRESH=1 сносит индекс движка перед стартом.
    if [ "${FRESH:-0}" = "1" ]; then
        echo "=== FRESH=1: удаляю индекс ${BASE_DIR} ===" | tee -a "${log_file}"
        rm -rf "${BASE_DIR:?}"
        mkdir -p "${BASE_DIR}"
    fi

    echo "=== Job started at $(date) ===" | tee -a "${log_file}"
    echo "RUN_ID: ${RUN_ID}  engine=${ENGINE} phase=${PHASE} subset=${SUBSET}" | tee -a "${log_file}"

    cascade_activate "${conda_env}" || exit 1

    source "$project_root/cascade/services.sh" || exit 1
    trap stop_services EXIT

    nvidia-smi >> "${log_file}"

    cascade_cache "$cache_root"
    mkdir -p "${VLLM_CACHE_ROOT}" "${TORCH_HOME}" "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${PIP_CACHE_DIR}"

    if [ ! -d "${EMBED_MODEL}" ]; then
        echo "ERROR: нет эмбеддера ${EMBED_MODEL} — скачайте его на login-ноде" | tee -a "${log_file}"
        exit 1
    fi
    if [ ! -f "${graphbench_root}/$harness" ]; then
        echo "ERROR: нет ${graphbench_root}/$harness" | tee -a "${log_file}"
        echo "Клонируйте bond005/GraphRAG-Benchmark, см. GRAPHBENCH_ENGINES.md" | tee -a "${log_file}"
        exit 1
    fi

    export LLM_API_KEY="$VLLM_SERVE_TOKEN" OPENAI_API_KEY="$VLLM_SERVE_TOKEN"
}

graphbench_llm() {
    echo "=== Starting vLLM (${BIG_LLM_NAME}) on port ${BIG_LLM_PORT} ===" | tee -a "${log_file}"
    CUDA_VISIBLE_DEVICES="$1" start_vllm "${BIG_LLM_LOG}" 3600 log \
        vllm "${BIG_LLM_MODEL}" \
        --download-dir "${cache_root}" \
        --api-key "${VLLM_SERVE_TOKEN}" \
        --gpu-memory-utilization "$2" \
        --max-model-len 32768 \
        --served-model-name "${BIG_LLM_NAME}" \
        --port "${BIG_LLM_PORT}" \
        --tensor-parallel-size 1 \
        --trust_remote_code || exit 1
}

graphbench_run() {
    cd "${graphbench_root}" || exit 1

    local status
    local RUN_ARGS=(
        --subset "${SUBSET}"
        --phase "${PHASE}"
        --base_dir "${BASE_DIR}"
        --results_dir "${RESULTS_DIR}"
        --model_name "${BIG_LLM_NAME}"
        --llm_base_url "http://localhost:${BIG_LLM_PORT}/v1"
        "$@"
        --embed_size "${EMBED_SIZE}"
        --retrieve_topk "${RETRIEVE_TOPK}"
    )
    [ "${SAMPLE}" != "0" ] && RUN_ARGS+=(--sample "${SAMPLE}")

    echo "=== Starting $ENGINE (${PHASE}) ===" | tee -a "${log_file}"
    "$phase_python" "${project_root}/cascade/time_phase.py" \
        --out-dir "${TIMING_DIR}" \
        --engine "${ENGINE}" \
        --dataset "graphrag_bench_${SUBSET}" \
        --model "${BIG_LLM_NAME}" \
        --corpus "${graphbench_root}/Datasets/Corpus/${SUBSET}.parquet" \
        --note "subset=${SUBSET}" \
        --note "harness=$harness" \
        -- "$phase_python" "$harness" "${RUN_ARGS[@]}" >> "${log_file}" 2>&1
    status=$?
    echo "=== $ENGINE finished (exit ${status}) ===" | tee -a "${log_file}"

    "$phase_python" "${project_root}/natural_rag_evals/index_stats.py" "${TIMING_DIR}" >> "${log_file}" 2>&1 || true

    echo "=== Job finished at $(date) ===" | tee -a "${log_file}"
    return "$status"
}
