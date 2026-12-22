source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_tools
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Inference: Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api tools --require-first-tool
}
