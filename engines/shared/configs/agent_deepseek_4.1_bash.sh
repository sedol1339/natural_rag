source engines/shared/run.sh || return
CONFIG_NAME=agent_deepseek_4.1_bash
CONFIG_DESCRIPTION='Model (inference): DeepSeek V4.1 Flash 1017
Inference: Corpus agent with Bash (tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api deepseek/deepseek-v4.1-flash-1017
}
