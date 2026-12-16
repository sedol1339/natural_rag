CONFIG_NAME=wikontic_gigachat

run_rest_api() {
  local llm=gigachat-3.1-lightning
  local models=${MODELS_DIR:-}
  local qdrant_url=${WIKONTIC_QDRANT_URL:-}
  if [[ -z $models ]]; then
    printf 'Укажите каталог локальных моделей в MODELS_DIR.\n' >&2
    return 1
  fi
  if [[ -z $qdrant_url ]]; then
    printf 'Укажите адрес запущенного Qdrant в WIKONTIC_QDRANT_URL.\n' >&2
    return 1
  fi
  local llm_path=${LLM_MODEL_PATH:-$models/$llm}
  local llm_port=${LLM_PORT:-8000} gpus=${CUDA_VISIBLE_DEVICES-0}
  local api_key
  api_key=$(python -c 'import secrets; print(secrets.token_hex(16))') || return

  check_vllm "$llm_path" "$llm_port" || return
  prepare_rest_api "${WIKONTIC_IMAGE:-natural-rag-wikontic}" || return
  start_vllm "$llm" "$llm_path" "$llm_port" "${LLM_GPUS-$gpus}" "$api_key" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.65}" \
    --max-model-len 32768 --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" || return

  OPENAI_API_KEY=$api_key start_engine \
    --openai-base-url "http://127.0.0.1:$llm_port/v1" \
    --llm-model "$llm" --answer-model "$llm" --qdrant-url "$qdrant_url"
}
