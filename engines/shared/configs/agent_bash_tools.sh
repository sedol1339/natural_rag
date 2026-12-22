source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_tools
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking disabled uses Bash to explore the corpus. The first step requires a tool call (tool_choice=required).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api tools --require-first-tool
}
