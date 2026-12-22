# Called by start_engine. Each worker gets only its data directory and IPC socket.
start_sandboxes() {
  local mode modes
  IFS=, read -ra modes <<< "$SANDBOXES"
  engine_docker_args+=(--env "SANDBOXES=$SANDBOXES")
  if [[ ${SANDBOX_SHARED_WORKSPACE:-0} == 1 ]]; then
    mkdir -m 700 "$runtime_dir/workspace" || return
    engine_docker_args+=(--mount "type=bind,src=$runtime_dir/workspace,dst=/workspace")
  fi
  for mode in "${modes[@]}"; do
    case $mode in
      read) start_sandbox read "${SANDBOX_TOOLS:-bash}" "$index_dir" ,readonly || return ;;
      write)
        if [[ ${SANDBOX_SHARED_WORKSPACE:-0} == 1 ]]; then
          start_sandbox write "${SANDBOX_WRITE_TOOLS:-bash}" "$index_dir" ,readonly || return
          continue
        fi
        mkdir -m 700 "$runtime_dir/workspace" || return
        engine_docker_args+=(--mount "type=bind,src=$runtime_dir/workspace,dst=/workspace")
        start_sandbox write "${SANDBOX_WRITE_TOOLS:-bash}" "$runtime_dir/workspace" "" || return ;;
      *) printf 'Unknown sandbox: %s\n' "$mode" >&2; return 1 ;;
    esac
  done
}

start_sandbox() {
  local name=$1 tools=$2 data=$3 flags=$4 id
  local ipc=$runtime_dir/$name-ipc
  local quota cpu=() extra=()
  if [[ $name == read && -n ${INDEX_SOURCES[/roc]:-} ]]; then
    extra+=(--mount "type=bind,src=${INDEX_SOURCES[/roc]}/docs,dst=/corpus/roc,readonly")
  fi
  if [[ ${SANDBOX_SHARED_WORKSPACE:-0} == 1 ]]; then
    local access=,readonly
    if [[ $name == write ]]; then access=; fi
    extra+=(--mount "type=bind,src=$runtime_dir/workspace,dst=/workspace$access")
  fi
  quota=$(docker info --format '{{.CPUCfsQuota}}') || return
  if [[ $quota == true ]]; then cpu=(--cpus 1); fi
  mkdir -m 700 "$ipc" || return
  engine_docker_args+=(--mount "type=bind,src=$ipc,dst=/$name-ipc")
  id=$(docker create --name "$engine_container-$name" "${docker_user_args[@]}" \
    --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --pids-limit 64 --memory 512m "${cpu[@]}" --ipc none \
    --tmpfs /tmp:rw,nosuid,nodev,size=64m,mode=1777 \
    --mount "type=bind,\"src=${data//\"/\"\"}\",dst=/corpus$flags" \
    "${extra[@]}" --mount "type=bind,src=$ipc,dst=/ipc,readonly" \
    "${SANDBOX_IMAGE:-natural-rag-sandbox}" --tools "$tools") || return
  aux_containers+=("$id")
  docker start "$id" >/dev/null || return
}
