CONFIG_NAME=agent_deepseek_4.1_bash_llms
source engines/agent/run.sh

run_rest_api() {
  run_agent_api deepseek/deepseek-v4.1-flash-1017 --guide
}
