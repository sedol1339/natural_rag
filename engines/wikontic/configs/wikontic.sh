CONFIG_NAME=wikontic
CONFIG_DESCRIPTION='Model (indexing & inference): Qwen3.6-35B-A3B
Model (embeddings): facebook/contriever
Indexing: Wikontic extracts triples and stores them with aliases in Qdrant.
Inference: Wikontic graph search (hop_depth=1).'

start_wikontic_qdrant() {
  local storage=$index_dir/qdrant_storage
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
      printf 'Qdrant for Wikontic is available at %s\n' "$qdrant_url" >&2
      return 0
    fi
    [[ $(docker inspect --format '{{.State.Running}}' "$container") == true ]] || break
    sleep 1
  done
  printf 'Qdrant failed to start (%s).\n' "$container" >&2
  docker logs --tail 40 "$container" >&2
  return 1
}

run_rest_api() {
  local llm=${LLM_MODEL_NAME:-Qwen3.6-35B-A3B}
  local qdrant_url=${WIKONTIC_QDRANT_URL:-}
  prepare_rest_api "${WIKONTIC_IMAGE:-natural-rag-wikontic}" || return
  local batch_size=${WIKONTIC_BATCH_SIZE:-8}
  LLM_MAX_NUM_SEQS="$batch_size" serve_models vllm Qwen3.6-35B-A3B-BF16 --alias "$llm" || return
  if [[ -z $qdrant_url ]]; then
    start_wikontic_qdrant || { stop_rest_api 1; return 1; }
  else
    engine_docker_args+=(--env WIKONTIC_QDRANT_API_KEY)
  fi

  start_engine \
    --batch-size "$batch_size" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --llm-model "$llm" --answer-model "$llm" --qdrant-url "$qdrant_url"
}
