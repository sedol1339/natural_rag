CONFIG_NAME=agent_qwen3_5_9b_bash_llms
source engines/agent/run.sh

run_rest_api() {
  run_openrouter_bash_agent qwen/qwen3.5-9b \
    --guide-steps "${AGENT_GUIDE_STEPS:-32}" --guide-model "${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}"
}
