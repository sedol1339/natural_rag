CONFIG_NAME=agent_gpt_6_2_sol_bash_llms
source engines/agent/run.sh

run_rest_api() {
  run_openrouter_bash_agent openai/gpt-6.2-sol \
    --guide-steps "${AGENT_GUIDE_STEPS:-32}" --guide-model "${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}"
}
