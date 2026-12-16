# Общий запуск для конфигов агента.
start_agent_sandbox() {
  local tools=$1 ipc=$runtime_dir/ipc id
  local quota cpu=()
  quota=$(docker info --format '{{.CPUCfsQuota}}') || return
  if [[ $quota == true ]]; then cpu=(--cpus 1); fi
  mkdir -m 700 "$ipc" || return
  engine_mounts=(--mount "type=bind,src=$ipc,dst=/ipc")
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
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  start_agent_sandbox "$tools" || { stop_rest_api 1; return 1; }
  start_engine --tools "$tools" --llm-model "${LLM_MODEL:-gpt-4o-mini}" \
    --openai-base-url "${OPENAI_BASE_URL:-https://api.openai.com/v1}" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}"
}
