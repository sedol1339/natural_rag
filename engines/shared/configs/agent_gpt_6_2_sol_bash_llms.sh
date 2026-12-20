source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_2_sol_bash_llms
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api openai/gpt-6.2-sol --guide-dir /llms
}
