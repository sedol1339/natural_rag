CONFIG_NAME=agent_deepseek_v4_1_flash_1017_bash_llms
source engines/agent/run.sh

run_rest_api() {
  run_openrouter_bash_agent deepseek/deepseek-v4.1-flash-1017 \
    --guide-steps "${AGENT_GUIDE_STEPS:-32}" --guide-model "${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}"
}
