source engines/shared/run.sh || return
CONFIG_NAME=agent_deepseek_v4_1_flash_1017_bash
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api deepseek/deepseek-v4.1-flash-1017
}
