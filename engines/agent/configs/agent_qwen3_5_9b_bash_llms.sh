source engines/agent/configs/agent_qwen3_5_9b_bash.sh
CONFIG_NAME=agent_qwen3_5_9b_bash_llms

run_rest_api() {
  run_qwen_agent --guide-steps "${AGENT_GUIDE_STEPS:-32}" --guide-model "${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}"
}
