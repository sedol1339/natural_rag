CONFIG_NAME=agent_bash_tools
source engines/agent/run.sh

run_rest_api() {
  run_agent_api tools --require-first-tool
}
