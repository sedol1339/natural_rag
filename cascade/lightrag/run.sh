#!/usr/bin/env bash
# HTTP-пресет на одной GPU.
set -euo pipefail

: "${CLIENT_PYTHON:?Запустите через cascade/job.sh}"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
SERVER_PYTHON="$PROJECT_ROOT/engines/lightrag/.venv/bin/python"
for interpreter in "$CLIENT_PYTHON" "$SERVER_PYTHON"; do
    if [[ ! -x "$interpreter" ]]; then
        echo "Не найден интерпретатор $interpreter" >&2
        exit 1
    fi
done

DATASET_NAME="${DATASET_NAME:?Укажите имя датасета в datasets/}"
export DATASET_NAME DATASET_PATH="datasets/${DATASET_NAME}"

# Параметры моделей фиксированы независимо от окружения login-узла.
export LLM_MODEL=Qwen2.5-14B-Instruct EMBED_MODEL=gte-multilingual-base EMBEDDING_DIM=768
export OPENAI_API_KEY=local-vllm-placeholder
export QUERY_MODE=hybrid LLM_CACHE=true MAX_PARALLEL_INSERT=16

mkdir -p generated
OUTPUT_DIR=$(mktemp -d "generated/light-${SLURM_JOB_ID:-local}-XXXXXXXX")
export OUTPUT_DIR
echo "Результаты: $OUTPUT_DIR"

source "$PROJECT_ROOT/cascade/services.sh"
trap stop_services EXIT
vllm="$HOME/.conda/envs/lightrag/bin/vllm"
models=/userspace/kms/models
llm_port=$(find_free_port "$CLIENT_PYTHON")
start_vllm "$OUTPUT_DIR/vllm_llm.log" 2700 "http://127.0.0.1:$llm_port/health" \
    "$vllm" "$models/LLMs/$LLM_MODEL" --served-model-name "$LLM_MODEL" \
    --api-key "$OPENAI_API_KEY" --port "$llm_port" --gpu-memory-utilization 0.65 \
    --max-model-len 32768 --tensor-parallel-size 1
embed_port=$(find_free_port "$CLIENT_PYTHON")
start_vllm "$OUTPUT_DIR/vllm_embed.log" 2700 "http://127.0.0.1:$embed_port/health" \
    "$vllm" "$models/$EMBED_MODEL" --served-model-name "$EMBED_MODEL" \
    --api-key "$OPENAI_API_KEY" --port "$embed_port" --gpu-memory-utilization 0.2 \
    --hf-overrides '{"architectures": ["GteNewModel"]}' --trust_remote_code
export OPENAI_BASE_URL="http://127.0.0.1:$llm_port/v1" EMBED_BASE_URL="http://127.0.0.1:$embed_port/v1"

port=$(find_free_port "$CLIENT_PYTHON")
"$SERVER_PYTHON" engines/lightrag/serve.py --host 127.0.0.1 --port "$port" \
    --index-dir "$OUTPUT_DIR/$DATASET_NAME/index" &
cascade_pids+=("$!")

client=("$CLIENT_PYTHON" -m natural_rag_evals)
data=(--dataset-path "$DATASET_PATH" --output-dir "$OUTPUT_DIR")
api=(--url "http://127.0.0.1:$port")
"${client[@]}" index "${data[@]}" "${api[@]}" --index-timeout 1800
"${client[@]}" infer "${data[@]}" "${api[@]}" --params '{"query_mode":"hybrid"}'
stop_services
if [[ -n "${JUDGE_BASE_URL:-}" ]]; then
    OPENAI_BASE_URL="$JUDGE_BASE_URL" OPENAI_API_KEY="${JUDGE_API_KEY:-token-abc123}" \
        "${client[@]}" evaluate "${data[@]}"
fi
