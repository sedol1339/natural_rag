CONFIG_NAME=agent_qwen3_5_9b_bash_llms
source engines/agent/run.sh

run_rest_api() {
  run_agent_api qwen/qwen3.5-9b --guide
}
