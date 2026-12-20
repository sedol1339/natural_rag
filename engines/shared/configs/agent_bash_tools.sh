source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_tools
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api tools --require-first-tool
}
