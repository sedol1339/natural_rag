source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_thinking_llms
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api thinking --guide-dir /llms
}
