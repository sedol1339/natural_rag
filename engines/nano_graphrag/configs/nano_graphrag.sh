CONFIG_NAME=nano_graphrag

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

  check_vllm "$llm_path" "$embed_path" "$llm_port" "$embed_port" || return
  prepare_rest_api "${NANO_GRAPHRAG_IMAGE:-natural-rag-nano-graphrag}" || return
  MODEL_PATH="$llm_path" MODEL_PORT="$llm_port" MODEL_GPUS="${LLM_GPUS-$gpus}" \
    serve_model local "$llm" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.92}" \
    --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" \
    --language-model-only --enforce-eager --max-model-len 32768 \
    --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}' || return
  MODEL_PATH="$embed_path" MODEL_PORT="$embed_port" MODEL_GPUS="${EMBEDDING_GPUS-$gpus}" \
    serve_model local "$embedder" \
    --gpu-memory-utilization "${EMBEDDING_GPU_MEMORY_UTILIZATION:-0.05}" \
    --hf-overrides '{"architectures":["GteNewModel"]}' --trust-remote-code || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --embed-model "$embedder" --embedding-dim 768 \
    --structured-community-reports
}
