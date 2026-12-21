source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_3_astra_bash_roc
USE_INDEX=(plain:/index roc:/roc)

run_rest_api() {
  run_agent_api openai/gpt-6.3-astra --max-completion-tokens 4096 --guide-dir /roc --roc
}
