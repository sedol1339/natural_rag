CONFIG_NAME=agent_qwen3_5_9b_bash
source engines/agent/run.sh

run_rest_api() {
  run_openrouter_bash_agent qwen/qwen3.5-9b
}
