source engines/shared/run.sh || return
CONFIG_NAME=agent_qwen3_5_9b_bash_llms
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api qwen/qwen3.5-9b --guide-dir /llms
}
