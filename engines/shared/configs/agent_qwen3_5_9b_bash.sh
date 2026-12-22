source engines/shared/run.sh || return
CONFIG_NAME=agent_qwen3_5_9b_bash
CONFIG_DESCRIPTION='An agent powered by Qwen3.5-9B uses Bash to explore the corpus (tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api qwen/qwen3.5-9b
}
