source engines/shared/run.sh || return
CONFIG_NAME=agent_deepseek_4.1_bash_llms
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api deepseek/deepseek-v4.1-flash-1017 --guide-dir /llms
}
