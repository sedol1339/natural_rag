CONFIG_NAME=dense_512

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  local models=${MODELS_DIR:-}
  if [[ -z $models ]]; then
    printf 'Укажите каталог локальных моделей в MODELS_DIR.\n' >&2
    return 1
  fi
  local llm_path=${LLM_MODEL_PATH:-$models/$llm} embed_path=${EMBEDDING_MODEL_PATH:-$models/$embedder}
  local llm_port=${LLM_PORT:-8000} embed_port=${EMBEDDING_PORT:-8002}
  local gpus=${CUDA_VISIBLE_DEVICES-0}
  local api_key
  api_key=$(python -c 'import secrets; print(secrets.token_hex(16))') || return

  check_vllm "$llm_path" "$embed_path" "$llm_port" "$embed_port" || return
  prepare_rest_api "${DENSE_IMAGE:-natural-rag-dense}" || return
  # Обе модели по умолчанию делят одну A100 на 80 ГиБ.
  start_vllm "$llm" "$llm_path" "$llm_port" "${LLM_GPUS-$gpus}" "$api_key" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.92}" \
    --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" \
    --language-model-only --enforce-eager --max-model-len 32768 \
    --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --default-chat-template-kwargs '{"enable_thinking":false}' || return
  start_vllm "$embedder" "$embed_path" "$embed_port" "${EMBEDDING_GPUS-$gpus}" "$api_key" \
    --gpu-memory-utilization "${EMBEDDING_GPU_MEMORY_UTILIZATION:-0.05}" \
    --hf-overrides '{"architectures":["GteNewModel"]}' --trust-remote-code || return

  OPENAI_API_KEY=$api_key EMBED_API_KEY=$api_key start_engine \
    --openai-base-url "http://127.0.0.1:$llm_port/v1" --answer-model "$llm" \
    --embed-base-url "http://127.0.0.1:$embed_port/v1" --embed-model "$embedder" \
    --chunk-size 512
}
