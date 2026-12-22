source engines/shared/run.sh || return
CONFIG_NAME=agent_python_thinking
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Inference: Corpus agent with Bash and Python (thinking on, tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools bash,python
}
