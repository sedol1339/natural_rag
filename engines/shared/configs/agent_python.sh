source engines/shared/run.sh || return
CONFIG_NAME=agent_python
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools bash,python
}
