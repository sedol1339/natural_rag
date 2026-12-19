# Общий запуск для конфигов агента.
source runs/corpus_agent.sh

start_agent_sandbox() {
  start_corpus_sandbox "$1" "$engine_image" \
    "type=bind,\"src=${index_dir//\"/\"\"}\",dst=/corpus,readonly" sandbox /ipc
}

run_agent_api() {
  local tools=$1 llm=$2
  shift 2
  start_agent_sandbox "$tools" || { stop_rest_api 1; return 1; }
  start_engine --tools "$tools" --llm-model "$llm" \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "$@"
}

run_openrouter_bash_agent() {
  local model=$1
  shift
  local previous= arg
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  start_agent_sandbox bash || { stop_rest_api 1; return 1; }
  serve_models openrouter "$model" || return
  for arg in "$@"; do
    if [[ $previous == --guide-model && $arg != "$model" ]]; then
      serve_models openrouter "$arg" || return
    fi
    previous=$arg
  done
  start_engine \
    --tools bash --llm-model "$model" --openai-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "$@"
}
