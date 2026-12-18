CONFIG_NAME=hipporag

run_rest_api() {
  local llm=Qwen3.6-35B-A3B-BF16-DFlash embedder=gte-multilingual-base
  # HippoRAG selects its OpenAI embedding client by the text-embedding prefix.
  local embed_alias=text-embedding-gte-multilingual-base
  local models=${MODELS_DIR:-}
  if [[ -z $models ]]; then
    printf 'Укажите каталог локальных моделей в MODELS_DIR.\n' >&2
    return 1
  fi
  local llm_path=${LLM_MODEL_PATH:-$models} embed_path=${EMBEDDING_MODEL_PATH:-$models/$embedder}
  local llm_port=${LLM_PORT:-8000} embed_port=${EMBEDDING_PORT:-8002}
  local gpus=${CUDA_VISIBLE_DEVICES-0}

  check_vllm "$llm_path" "$embed_path" "$llm_port" "$embed_port" || return
  prepare_rest_api "${HIPPORAG_IMAGE:-natural-rag-hipporag}" || return
  MODEL_PATH="$llm_path" MODEL_PORT="$llm_port" MODEL_GPUS="${LLM_GPUS-$gpus}" \
    serve_qwen_dflash "$llm" || return
  MODEL_PATH="$embed_path" MODEL_PORT="$embed_port" MODEL_GPUS="${EMBEDDING_GPUS-$gpus}" \
    serve_model local "$embed_alias" \
    --gpu-memory-utilization "${EMBEDDING_GPU_MEMORY_UTILIZATION:-0.05}" \
    --hf-overrides '{"architectures":["GteNewModel"]}' --trust-remote-code || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embed_alias"
}
