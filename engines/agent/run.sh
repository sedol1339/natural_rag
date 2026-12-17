# Общий запуск для конфигов агента.
start_agent_sandbox() {
  local tools=$1 ipc=$runtime_dir/ipc id
  local quota cpu=()
  quota=$(docker info --format '{{.CPUCfsQuota}}') || return
  if [[ $quota == true ]]; then cpu=(--cpus 1); fi
  mkdir -m 700 "$ipc" || return
  engine_docker_args=(--mount "type=bind,src=$ipc,dst=/ipc")
  id=$(docker create --name "$engine_container-sandbox" "${docker_user_args[@]}" \
    --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --pids-limit 64 --memory 512m "${cpu[@]}" --ipc none \
    --tmpfs /tmp:rw,nosuid,nodev,size=64m,mode=1777 \
    --mount "type=bind,\"src=${index_dir//\"/\"\"}\",dst=/corpus,readonly" \
    --mount "type=bind,src=$ipc,dst=/ipc,readonly" \
    --entrypoint python "$engine_image" /app/components/sandbox.py --tools "$tools") || return
  aux_containers+=("$id")
  docker start "$id" >/dev/null || return
}

run_agent_api() {
  local tools=$1
  local llm=gigachat-3.1-lightning
  local models=${MODELS_DIR:-}
  if [[ -z $models ]]; then
    printf 'Укажите каталог локальных моделей в MODELS_DIR.\n' >&2
    return 1
  fi
  local llm_path=${LLM_MODEL_PATH:-$models/$llm}
  local llm_port=${LLM_PORT:-8000}
  local gpus=${CUDA_VISIBLE_DEVICES-0}
  local api_key
  api_key=$(python -c 'import secrets; print(secrets.token_hex(16))') || return

  check_vllm "$llm_path" "$llm_port" || return
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  start_vllm "$llm" "$llm_path" "$llm_port" "${LLM_GPUS-$gpus}" "$api_key" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.65}" \
    --max-model-len 32768 --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" \
    --enable-auto-tool-choice --tool-call-parser gigachat3 || return
  start_agent_sandbox "$tools" || { stop_rest_api 1; return 1; }
  OPENAI_API_KEY=$api_key start_engine --tools "$tools" --llm-model "$llm" \
    --openai-base-url "http://127.0.0.1:$llm_port/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}"
}

run_openrouter_bash_agent() {
  local model=$1
  shift
  local api_key=${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  start_agent_sandbox bash || { stop_rest_api 1; return 1; }
  if [[ -n ${OPENROUTER_PROXY:-} && ${RAG_LOG_REQUESTS:-0} != 1 ]]; then
    engine_docker_args+=(--env https_proxy --env no_proxy= --env NO_PROXY=)
  fi
  https_proxy=${OPENROUTER_PROXY:-} OPENAI_API_KEY="$api_key" start_engine \
    --tools bash --llm-model "$model" --openai-base-url https://openrouter.ai/api/v1 \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "$@"
}
