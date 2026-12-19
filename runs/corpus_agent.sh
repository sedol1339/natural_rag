# Общий запуск изолированных инструментов для движков после prepare_rest_api.
start_corpus_sandbox() {
  local tools=$1 image=$2 corpus=$3 name=$4 socket_dir=$5 id
  local ipc=$runtime_dir/$name-ipc
  local quota cpu=()
  quota=$(docker info --format '{{.CPUCfsQuota}}') || return
  if [[ $quota == true ]]; then cpu=(--cpus 1); fi
  mkdir -m 700 "$ipc" || return
  engine_docker_args+=(--mount "type=bind,src=$ipc,dst=$socket_dir")
  id=$(docker create --name "$engine_container-$name" "${docker_user_args[@]}" \
    --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --pids-limit 64 --memory 512m "${cpu[@]}" --ipc none \
    --tmpfs /tmp:rw,nosuid,nodev,size=64m,mode=1777 \
    --mount "$corpus" \
    --mount "type=bind,src=$ipc,dst=/ipc,readonly" \
    --entrypoint python "$image" -m components.sandbox --tools "$tools") || return
  aux_containers+=("$id")
  docker start "$id" >/dev/null || return
}

start_roc_sandbox() {
  local workspace=$runtime_dir/roc
  mkdir -m 700 "$workspace" || return
  engine_docker_args+=(--mount "type=bind,src=$workspace,dst=/roc")
  start_corpus_sandbox bash "${AGENT_IMAGE:-natural-rag-agent}" \
    "type=bind,src=$workspace,dst=/corpus" roc /roc-ipc
}
