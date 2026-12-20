CONFIG_NAME=agent_gpt_6_2_sol_bash_llms
source engines/agent/run.sh

run_rest_api() {
  run_agent_api openai/gpt-6.2-sol --guide
}
