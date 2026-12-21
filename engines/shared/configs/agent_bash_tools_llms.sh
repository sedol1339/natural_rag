source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_tools_llms
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api tools --require-first-tool --guide-dir /llms
}
