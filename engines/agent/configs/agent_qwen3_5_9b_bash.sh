CONFIG_NAME=agent_qwen3_5_9b_bash
source engines/agent/run.sh

run_rest_api() { run_qwen_agent; }

run_qwen_agent() {
  local api_key=${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  start_agent_sandbox bash || { stop_rest_api 1; return 1; }
  if [[ -n ${OPENROUTER_PROXY:-} ]]; then
    engine_docker_args+=(--env https_proxy --env no_proxy= --env NO_PROXY=)
  fi
  https_proxy=${OPENROUTER_PROXY:-} OPENAI_API_KEY="$api_key" start_engine \
    --tools bash --llm-model qwen/qwen3.5-9b --openai-base-url https://openrouter.ai/api/v1 \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}" "$@"
}
