CONFIG_NAME=agent_dense_bash_thinking_llms
source engines/agent/run.sh

run_rest_api() {
  run_agent_api thinking --dense-top-k 10 --guide
}
