#!/bin/bash
#SBATCH --job-name=gb_ragu
#SBATCH --partition=a100
#SBATCH --error="logs/%x-%j.err"
#SBATCH --output="logs/%x-%j.log"
#SBATCH --open-mode=append
#SBATCH --nodelist=ngpu05

project_root="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$project_root/cascade/graphbench.sh" || exit 1
graphbench_prepare ragu gb_ragu run_ragu.py

# У RAGU отдельный OpenAI-совместимый сервер эмбеддингов. Без --embed_base_url
# запросы ушли бы на генеративную модель.
EMBED_LOG="$logs_dir/vllm_embed.log"
EMBED_MODEL_NAME="${EMBED_MODEL_NAME:-bge-large-en-v1.5}"
EMBED_PORT="${EMBED_PORT:-8002}"

# У bge окно 512 токенов, и сервер отвечает 400 на всё, что длиннее. Без явного
# лимита RAGU шлёт тексты как есть, ICL-примеры в 2121 токен улетают в отказ, а
# вслед за ними падает извлечение сущностей по ВСЕМ чанкам — граф выходит
# пустой. 500 вместо 512 — запас на [CLS]/[SEP]. Токенизатор берём локальный, с
# самой модели: на ноде TRANSFORMERS_OFFLINE=1, скачать tiktoken неоткуда.
EMBED_TOKEN_LIMIT="${EMBED_TOKEN_LIMIT:-500}"

# Две модели на одной карте: генеративной 0.65, эмбеддеру 0.20. Те же доли, что
# в run_universal_ragu.sh для одногопушного случая.
LLM_MEM_UTIL="${LLM_MEM_UTIL:-0.65}"
EMBED_MEM_UTIL="${EMBED_MEM_UTIL:-0.20}"
LLM_GPUS="${LLM_GPUS:-0}"
EMBED_GPUS="${EMBED_GPUS:-0}"

# ICL задан статьёй, и дефолт раннера ему НЕ соответствует. Подпись к таблице 1:
# «RAGU rows use ICL=1 and Val=yes». У run_ragu.py --icl_enabled по умолчанию
# False, а --icl_num_examples равно 2 — то есть без этих двух строк получилась бы
# строка из абляции (ICL=0), а не заголовочная. Не «чинить» обратно на дефолт.
# Val=yes — это и есть дефолт, поэтому --noval не передаём.
ICL_NUM_EXAMPLES="${ICL_NUM_EXAMPLES:-1}"

# Движок поиска — local, как во всех остальных прогонах сравнения. Дефолт
# раннера здесь mix, но брать его нельзя: движок поиска должен быть один и тот
# же везде, иначе строки таблицы меряют разные вещи. Выбор у run_ragu.py:
# local | global | mix (query_plan из нашего engines/ragu/ragu_run.py тут недоступен).
SEARCH_ENGINE="${SEARCH_ENGINE:-local}"

graphbench_llm "$LLM_GPUS" "$LLM_MEM_UTIL"

# ---------- vLLM: эмбеддер ----------
# bge-large-en-v1.5 — это BertModel, у него нет генеративной головы, и vLLM сам
# поднимает его в режиме пулинга. Отдельный флаг задачи не нужен: так же, без
# него, эмбеддер поднимается в run_universal_ragu.sh.
echo "=== Starting vLLM embeddings (${EMBED_MODEL_NAME}) on port ${EMBED_PORT} ===" | tee -a "${log_file}"
CUDA_VISIBLE_DEVICES=${EMBED_GPUS} start_vllm "${EMBED_LOG}" 3600 log \
    vllm "${EMBED_MODEL}" \
    --download-dir "${cache_root}" \
    --api-key "${VLLM_SERVE_TOKEN}" \
    --gpu-memory-utilization ${EMBED_MEM_UTIL} \
    --served-model-name "${EMBED_MODEL_NAME}" \
    --port "${EMBED_PORT}" \
    --trust_remote_code || exit 1

graphbench_run \
    --embed_model "${EMBED_MODEL_NAME}" \
    --embed_base_url "http://localhost:${EMBED_PORT}/v1" \
    --embedder_token_limit "${EMBED_TOKEN_LIMIT}" \
    --tokenizer_embedder_backend local \
    --tokenizer_embedder_name "${EMBED_MODEL}" \
    --search_engine "${SEARCH_ENGINE}" \
    --icl_enabled \
    --icl_num_examples "${ICL_NUM_EXAMPLES}"
