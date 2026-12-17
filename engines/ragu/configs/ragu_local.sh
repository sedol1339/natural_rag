CONFIG_NAME=ragu_local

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
  prepare_rest_api "${RAGU_IMAGE:-natural-rag-ragu}" || return
  MODEL_PATH="$llm_path" MODEL_PORT="$llm_port" MODEL_GPUS="${LLM_GPUS-$gpus}" \
    serve_model local "$llm" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.92}" \
    --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" \
    --language-model-only --enforce-eager --max-model-len 32768 \
    --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --default-chat-template-kwargs '{"enable_thinking":false}' || return
  MODEL_PATH="$embed_path" MODEL_PORT="$embed_port" MODEL_GPUS="${EMBEDDING_GPUS-$gpus}" \
    serve_model local "$embedder" \
    --gpu-memory-utilization "${EMBEDDING_GPU_MEMORY_UTILIZATION:-0.05}" \
    --hf-overrides '{"architectures":["GteNewModel"]}' --trust-remote-code || return

  start_engine \
    --log-level "${RAGU_LOG_LEVEL:-TRACE}" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" \
    --builder-model-name "$llm" --assistant-model-name "$llm" \
    --embedding-model-name "$embedder" --embedding-dim 768 --embed-batch-size 32 \
    --decision-model-name '' --openai-rate-min-delay 2 --openai-rate-max-simultaneous 10 \
    --max-completion-tokens auto --llm-cache /work \
    --index-params '{"simple_chunk_size":2048,"simple_chunk_overlap":0,"use_llm_summarization":true}' \
    --query-params '{"query_engine":"local","qa_top_k":20,"use_chunks":true,"use_summary":false}'
}
