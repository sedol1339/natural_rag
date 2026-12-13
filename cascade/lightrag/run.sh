#!/usr/bin/env bash
# HTTP-пресет для двух уже запущенных локальных моделей в этом же задании.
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

# Параметры фиксированы независимо от окружения login-узла.
export DATASET_NAME=bl_tiny DATASET_PATH=datasets/bl_tiny
export LLM_MODEL=Qwen2.5-14B-Instruct EMBED_MODEL=gte-multilingual-base EMBEDDING_DIM=768
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 EMBED_BASE_URL=http://127.0.0.1:8002/v1
export OPENAI_API_KEY=local-vllm-placeholder
export QUERY_MODE=hybrid SHORT_ANSWERS=0 LLM_CACHE=true MAX_PARALLEL_INSERT=16

mkdir -p generated
OUTPUT_DIR=$(mktemp -d "generated/light-${SLURM_JOB_ID:-local}-XXXXXXXX")
export OUTPUT_DIR
echo "Результаты: $OUTPUT_DIR"
port=$("$CLIENT_PYTHON" -c 'import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])')

"$SERVER_PYTHON" engines/lightrag/serve.py --host 127.0.0.1 --port "$port" \
    --index-dir "$OUTPUT_DIR/$DATASET_NAME/index" &
server_pid=$!
stop_server() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
}
trap stop_server EXIT

client=("$CLIENT_PYTHON" -m natural_rag_evals)
data=(--dataset-path "$DATASET_PATH" --output-dir "$OUTPUT_DIR")
api=(--url "http://127.0.0.1:$port")
"${client[@]}" index "${data[@]}" "${api[@]}" --index-timeout 1800
"${client[@]}" infer "${data[@]}" "${api[@]}" --params '{"query_mode":"hybrid"}'
stop_server
trap - EXIT
"${client[@]}" evaluate "${data[@]}" --no-judge
