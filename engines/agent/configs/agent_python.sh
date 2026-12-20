CONFIG_NAME=agent_python
source engines/agent/run.sh

run_rest_api() {
  run_agent_api thinking --tools bash,python
}
