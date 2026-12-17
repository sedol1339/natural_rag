CONFIG_NAME=wikontic

start_wikontic_qdrant() {
  local storage=$index_dir/qdrant_storage
  if [[ ! -d $storage && ( -e $index_dir/manifest.json || -e $index_dir/manifest.json.tmp ) ]]; then
    printf 'В %s есть манифест без локальной базы Qdrant. Укажите прежний Qdrant в WIKONTIC_QDRANT_URL или переместите старый index/ перед новой индексацией.\n' "$index_dir" >&2
    return 1
  fi
  mkdir -p -- "$storage" || return
  # Reserve one container name per storage directory, including across launchers.
  local storage_hash container
  storage_hash=$(printf '%s' "$storage" | sha256sum) || return
  container=wikontic-qdrant-${storage_hash%% *}
  docker create --name "$container" "${docker_user_args[@]}" \
    --publish 127.0.0.1::6333 \
    --mount "type=bind,\"src=${storage//\"/\"\"}\",dst=/qdrant/storage" \
    --env QDRANT__STORAGE__SNAPSHOTS_PATH=/qdrant/storage/snapshots \
    --env QDRANT__SERVICE__MAX_REQUEST_SIZE_MB=256 \
    --env QDRANT__TELEMETRY_DISABLED=true \
    "${WIKONTIC_QDRANT_IMAGE:-qdrant/qdrant:v1.18.3}" >/dev/null || return
  aux_containers+=("$container")
  docker start "$container" >/dev/null || return
  local address deadline=$((SECONDS + 60))
  address=$(docker port "$container" 6333/tcp) || return
  qdrant_url=http://$address
  while (( SECONDS < deadline )); do
    if curl --noproxy '*' -fs --max-time 2 -o /dev/null "$qdrant_url/readyz"; then
      printf 'Qdrant для Wikontic доступен по %s\n' "$qdrant_url" >&2
      return 0
    fi
    [[ $(docker inspect --format '{{.State.Running}}' "$container") == true ]] || break
    sleep 1
  done
  printf 'Qdrant не запустился (%s).\n' "$container" >&2
  docker logs --tail 40 "$container" >&2
  return 1
}

run_rest_api() {
  local llm=Qwen3.6-35B-A3B
  local models=${MODELS_DIR:-}
  local qdrant_url=${WIKONTIC_QDRANT_URL:-}
  if [[ -z $models ]]; then
    printf 'Укажите каталог локальных моделей в MODELS_DIR.\n' >&2
    return 1
  fi
  local llm_path=${LLM_MODEL_PATH:-$models/$llm}
  local llm_port=${LLM_PORT:-8000} gpus=${CUDA_VISIBLE_DEVICES-0}

  check_vllm "$llm_path" "$llm_port" || return
  prepare_rest_api "${WIKONTIC_IMAGE:-natural-rag-wikontic}" || return
  if [[ -z $qdrant_url ]]; then
    start_wikontic_qdrant || { stop_rest_api 1; return 1; }
  else
    engine_docker_args+=(--env WIKONTIC_QDRANT_API_KEY)
  fi
  MODEL_PATH="$llm_path" MODEL_PORT="$llm_port" MODEL_GPUS="${LLM_GPUS-$gpus}" \
    serve_model local "$llm" \
    --gpu-memory-utilization "${LLM_GPU_MEMORY_UTILIZATION:-0.92}" \
    --tensor-parallel-size "${LLM_TENSOR_PARALLEL:-1}" \
    --language-model-only --enforce-eager --max-model-len 32768 \
    --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --default-chat-template-kwargs '{"enable_thinking":false}' || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --answer-model "$llm" --qdrant-url "$qdrant_url"
}
