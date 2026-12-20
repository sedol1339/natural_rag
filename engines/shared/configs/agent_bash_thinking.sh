source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_thinking
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking
}
