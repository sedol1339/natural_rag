# Shared Bash functions for running experiments from the repository root.
source natural_rag/bash_scripts/engine_server.sh
source "${BASH_SOURCE[0]%/*}/sandbox.sh"

ENGINE_PORT=8080
work_dir_override=${WORK_DIR:-}
export LLM_PROXY_PORT=${LLM_PROXY_PORT:-8100}
export LLM_PROXY_URL=http://127.0.0.1:$LLM_PROXY_PORT
export LLM_PROXY_CACHE_PATH=${LLM_PROXY_CACHE_PATH-${XDG_CACHE_HOME:-$HOME/.cache}/natural-rag/model-cache.sqlite3}

prepare_rest_api() {
  if [[ -n ${engine_container:-} ]]; then
    printf 'Call stop_rest_api first.\n' >&2
    return 1
  fi
  engine_image=$1
  docker image inspect "$engine_image" >/dev/null || return
  local security
  security=$(docker info --format '{{json .SecurityOptions}}') || return
  docker_user_args=()
  # With rootless Docker, container UID 0 maps to the host user.
  if [[ $security != *name=rootless* ]]; then
    docker_user_args=(--user "$(id -u):$(id -g)")
  fi
  command -v curl >/dev/null || { printf 'curl is required.\n' >&2; return 1; }
  # Check that another server is not already listening on the engine port.
  python -c 'import socket, sys; socket.create_server(("127.0.0.1", int(sys.argv[1]))).close()' "$ENGINE_PORT" || return

  index_dir=$(realpath -m -- "${INDEX_DIR:?Source runs/set_paths.sh}") || return
  work_dir=$(realpath -m -- "${WORK_DIR:?Source runs/set_paths.sh}") || return
  if [[ $work_dir/ == "${index_dir%/}/"* || $index_dir/ == "${work_dir%/}/"* ]]; then
    printf 'INDEX_DIR and WORK_DIR must be separate, non-nested directories.\n' >&2
    return 1
  fi
  mkdir -p -- "$index_dir" "$work_dir" || return
  if (( $# == 1 )); then configure_llm_proxy || return; fi
  init_engine_runtime 40 "${ENGINE_LOG_DIR:-}" || return
  if [[ ${PRIVATE_INDEX_COPY:-0} == 1 ]]; then
    # Some graph stores open databases for writing even during inference.
    cp -a --reflink=auto -- "$index_dir" "$runtime_dir/index" || return
    index_dir=$runtime_dir/index
    INDEX_MOUNTS=(--mount "type=bind,src=$index_dir,dst=/index")
  fi
  aux_containers=()
  engine_docker_args=()
  engine_container="natural-rag-${runtime_dir##*/}"
  trap 'stop_rest_api "$?"' EXIT
  if (( $# > 1 )); then
    shift
    trap 'exit 130' INT
    trap 'exit 143' TERM
    if ! "$@" || ! configure_llm_proxy; then
      stop_rest_api 1
      return 1
    fi
  elif [[ $- == *i* ]]; then
    trap 'stop_rest_api 130' INT
    trap 'stop_rest_api 143' TERM
  fi
}

start_llm_proxy() {
  local deadline=$((SECONDS + 20))
  if ! curl --noproxy '*' -fs --max-time 2 -o /dev/null "$LLM_PROXY_URL/admin/health"; then
    if [[ -f ${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/natural-rag-models@.service ]]; then
      systemctl --user start "natural-rag-models@$LLM_PROXY_PORT.service" || return
    else
      mkdir -p generated || return
      # Start a separate session without terminal descriptors or client keys.
      env -u OPENAI_API_KEY -u OPENROUTER_KEY -u OPENROUTER_PROXY \
        -u LLM_PROXY_ROOT -u LLM_PROXY_LOG_DIRECTORY \
        VLLM_BIN="${VLLM_BIN:-vllm}" VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-2700}" \
        setsid -f python -m natural_rag.serve_models \
        </dev/null >>"generated/llm-proxy-$LLM_PROXY_PORT.log" 2>&1 || return
    fi
    until curl --noproxy '*' -fs --max-time 2 -o /dev/null "$LLM_PROXY_URL/admin/health"; do
      if (( SECONDS >= deadline )); then
        printf 'Failed to start the proxy at %s\n' "$LLM_PROXY_URL" >&2
        return 1
      fi
      sleep 0.1
    done
  fi
}

configure_llm_proxy() {
  local root
  start_llm_proxy || return
  root=$(realpath -m -- "${OUTPUT_DIR:?Source runs/set_paths.sh}/requests") || return
  mkdir -p -- "$root" || return
  LLM_PROXY_ROOT="$root" LLM_LOG_EMBEDDINGS=${LLM_LOG_EMBEDDINGS:-off} \
    python -m natural_rag.serve_models.control logging/root || return
  export LLM_PROXY_ROOT=$root
}

model_control() (
  # Pass Bash session variables to Python even if they are not exported.
  export MODELS_DIR CUDA_VISIBLE_DEVICES LLM_MODEL_PATH LLM_PORT LLM_GPUS LLM_CONTEXT_SIZE
  export EMBEDDING_MODEL_PATH EMBEDDING_PORT EMBEDDING_GPUS
  export RERANKER_MODEL_PATH RERANKER_PORT RERANKER_GPUS RERANKER_GPU_MEMORY_UTILIZATION
  export LLM_GPU_MEMORY_UTILIZATION LLM_MAX_NUM_SEQS EMBEDDING_GPU_MEMORY_UTILIZATION
  export OPENROUTER_KEY OPENROUTER_PROXY
  python -m natural_rag.serve_models.control "$@"
)

serve_models() {
  configure_llm_proxy || return
  model_control serve "$@"
}

prepare_warm_dense() {
  local mode=$1 root
  [[ -n ${RUNNER_WARM_REVISION:-} ]] || return 0
  root=$(realpath -m -- "${OUTPUT_DIR:?Source runs/set_paths.sh}/requests") || return
  if [[ ${INFERENCE_LLM:-} == Qwen4-35B-A3B && ${EMBEDDER:-} == gte-multilingual-base && ${USE_RERANKER:-0} == 0 ]]; then
    local LLM_GPU_MEMORY_UTILIZATION=${LLM_GPU_MEMORY_UTILIZATION:-0.85}
    mkdir -p -- "$root" || return
    export LLM_PROXY_ROOT=$root
    local presets=("Qwen4-35B-A3B-FP8${mode:+-$mode}" "$EMBEDDER-FP16")
    if ! model_control warm-start "$RUNNER_WARM_REVISION" "$RUNNER_WARM_TOKEN" reuse "${presets[@]}"; then
      printf '%s\n' 'Warm model pool unavailable. Restarting the model service.'
      systemctl --user restart "natural-rag-models@$LLM_PROXY_PORT.service" || return
      start_llm_proxy || return
      if ! model_control warm-start "$RUNNER_WARM_REVISION" "$RUNNER_WARM_TOKEN" cold "${presets[@]}"; then
        printf '%s\n' 'Warm model protocol unavailable. Using the cold model lifecycle.'
        systemctl --user restart "natural-rag-models@$LLM_PROXY_PORT.service"
        return
      fi
    fi
    LLM_PROXY_WARM_ACTIVE=1
    printf '%s\n' 'Warm model session configured with per-job APC isolation.'
  else
    printf '%s\n' 'Resolved models are outside the warm model pool. Restarting the model service.'
    systemctl --user restart "natural-rag-models@$LLM_PROXY_PORT.service"
  fi
}

stop_models() {
  python -m natural_rag.serve_models.control models/stop
}

start_engine() {
  local -x OPENAI_API_KEY=local EMBED_API_KEY=local
  local -a mounts=("${INDEX_MOUNTS[@]}")
  local destination=/index
  if [[ ${INDEX_MODE:-own} == replace ]]; then
    # An input index may use /index. Pass --index-dir to override the ENTRYPOINT default.
    destination=/output
    set -- "$@" --index-dir "$destination"
  fi
  if [[ ${INDEX_MODE:-own} != shared ]]; then
    mounts+=(--mount "type=bind,\"src=${index_dir//\"/\"\"}\",dst=$destination")
  fi
  server_log=$(realpath -m -- "$server_log") || return
  touch -- "$server_log" || return
  if [[ -n ${SANDBOXES:-} ]]; then
    start_sandboxes || { stop_rest_api 1; return 1; }
  fi
  # Host networking lets the container reach the local model APIs.
  docker create --name "$engine_container" --network host "${docker_user_args[@]}" \
    "${engine_docker_args[@]}" \
    --env OPENAI_API_KEY --env EMBED_API_KEY \
    --env PYTHONUNBUFFERED=1 --env NATURAL_RAG_SERVER_LOG=/run/natural-rag-server.log \
    --mount "type=bind,\"src=${server_log//\"/\"\"}\",dst=/run/natural-rag-server.log" \
    "${mounts[@]}" \
    --mount "type=bind,\"src=${work_dir//\"/\"\"}\",dst=/work" \
    "$engine_image" --host 127.0.0.1 --port "$ENGINE_PORT" "$@" >/dev/null || {
      stop_rest_api 1
      return 1
    }
  if [[ -n ${RUNNER_STATE:-} ]]; then
    docker start -a "$engine_container" >>"$server_log" 2>&1 &
    server_pid=$!
    # The HTTP server writes directly to this file, bypassing Docker logs.
    tail -n +1 -s 0.2 --pid="$server_pid" -f -- "$server_log" >&2 &
    server_log_pid=$!
  else
    docker start -a "$engine_container" >>"$server_log" 2> >(tee -a -- "$server_log" >&2) &
    server_pid=$!
  fi
  export NATURAL_RAG_SERVER_LOG="$server_log"
  printf 'Engine log: tail -f %q\n' "$server_log" >&2
  local deadline=$((SECONDS + 60))
  while kill -0 "$server_pid" 2>/dev/null && (( SECONDS < deadline )); do
    if curl --noproxy '*' -fs --max-time 2 -o /dev/null "http://127.0.0.1:$ENGINE_PORT/v1/health"; then
      return 0
    fi
    sleep 0.1
  done
  printf 'The engine server failed to start.\n' >&2
  stop_rest_api 1
  return 1
}

stop_rest_api() {
  local status=${1:-0} container
  [[ -n ${engine_container:-} ]] || return "$status"
  trap - EXIT INT TERM
  docker stop --time 2 "$engine_container" >/dev/null 2>&1 || true
  docker rm -f "$engine_container" >/dev/null 2>&1 || true
  engine_container=
  for container in "${aux_containers[@]}"; do
    docker stop "$container" >/dev/null 2>&1 || true
    docker rm -f "$container" >/dev/null 2>&1 || true
  done
  aux_containers=()
  if [[ ${KEEP_MODELS:-0} == 1 && $status == 0 ]]; then
    if ! python -m natural_rag.serve_models.control models/release; then
      status=1
      if [[ ${LLM_PROXY_WARM_ACTIVE:-0} == 1 ]]; then stop_models || true; fi
    fi
  else
    stop_models || status=1
  fi
  cleanup_engine_runtime "$status"
  unset NATURAL_RAG_SERVER_LOG
  return "$status"
}

# Call after sourcing the config. Clear previous selections even on failure.
load_model_preset() {
  local assignments role model
  unset MODEL_PRESET INDEXING_LLM INDEXING_HEAVY_LLM INFERENCE_LLM EMBEDDER RERANKER
  unset USE_INDEXING_LLM USE_INDEXING_HEAVY_LLM USE_INFERENCE_LLM USE_EMBEDDER USE_RERANKER
  assignments=$(command python -m natural_rag.model_presets "$@") || return
  MODEL_PRESET=$1
  while IFS='=' read -r role model; do
    if [[ -n $model ]]; then
      printf -v "$role" '%s' "$model"
      printf -v "USE_$role" '%d' 1
    else
      printf -v "USE_$role" '%d' 0
    fi
  done <<< "$assignments"
}

# Local tool parsing and thinking are independent of the experiment model ID.
serve_llm() {
  local model=$1 mode=${2:-} preset
  case $model in
    Qwen3.6-35B-A3B|Qwen3.5-2B|Qwen3.5-4B|Qwen3.5-9B) preset=$model-BF16 ;;
    Qwen3-30B-A3B-Instruct-2507|phi-4|T-lite-it-2.1) serve_models vllm "$model-BF16"; return ;;
    LFM2.5-24B-A2B-FP8) serve_models vllm "$model"; return ;;
    gemma-4-26B-A4B-it-qat-w4a16-ct) preset=$model ;;
    gpt-oss-20b)
      case $mode in
        ''|thinking|tools) serve_models vllm "$model-MXFP4" ;;
        *) echo "Unsupported LLM mode for $model: $mode" >&2; return 1 ;;
      esac
      return ;;
    Qwen4-35B-A3B)
      preset=$model-FP8
      if [[ ${USE_EMBEDDER:-0} == 1 || ${USE_RERANKER:-0} == 1 ]]; then
        local LLM_GPU_MEMORY_UTILIZATION=${LLM_GPU_MEMORY_UTILIZATION:-0.85}
      fi ;;
    */*) serve_models openrouter "$model"; return ;;
    *) echo "Unsupported LLM: $model" >&2; return 1 ;;
  esac
  serve_models vllm "$preset${mode:+-$mode}"
}

serve_pipeline_models() {
  serve_llm "$INDEXING_LLM" || return
  if [[ $INFERENCE_LLM != "$INDEXING_LLM" ]]; then
    serve_llm "$INFERENCE_LLM" || return
  fi
}
