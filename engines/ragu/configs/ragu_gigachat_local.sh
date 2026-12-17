CONFIG_NAME=ragu_gigachat_local

run_rest_api() {
  local llm=gigachat-3.1-lightning embedder=gte-multilingual-base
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
  prepare_rest_api "${RAGU_IMAGE:-natural-rag-ragu}" || return
  start_vllm "$llm" "$llm_path" "$llm_port" "${LLM_GPUS-$gpus}" "$api_key" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.65}" \
    --max-model-len 32768 --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" || return
  start_vllm "$embedder" "$embed_path" "$embed_port" "${EMBEDDING_GPUS-$gpus}" "$api_key" \
    --gpu-memory-utilization "${EMBEDDING_GPU_MEMORY_UTILIZATION:-0.2}" \
    --hf-overrides '{"architectures":["GteNewModel"]}' --trust-remote-code || return

  OPENAI_API_KEY=$api_key start_engine \
    --log-level "${RAGU_LOG_LEVEL:-TRACE}" \
    --openai-base-url "http://127.0.0.1:$llm_port/v1" \
    --embed-base-url "http://127.0.0.1:$embed_port/v1" \
    --builder-model-name "$llm" --assistant-model-name "$llm" \
    --embedding-model-name "$embedder" --embedding-dim 768 --embed-batch-size 32 \
    --decision-model-name '' --openai-rate-min-delay 2 --openai-rate-max-simultaneous 10 \
    --max-completion-tokens auto --llm-cache /work \
    --index-params '{"simple_chunk_size":2048,"simple_chunk_overlap":0,"use_llm_summarization":true}' \
    --query-params '{"query_engine":"local","qa_top_k":20,"use_chunks":true,"use_summary":false}'
}
