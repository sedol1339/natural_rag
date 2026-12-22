source engines/shared/run.sh || return
CONFIG_NAME=agent_python
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking enabled uses Bash and Python to explore the corpus (tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools bash,python
}
