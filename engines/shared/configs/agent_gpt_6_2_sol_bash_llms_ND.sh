source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_2_sol_bash_llms_ND
CONFIG_DESCRIPTION='An agent powered by GPT-6.2 Sol uses Bash to explore the corpus (tool_choice=auto).
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.
The answer prompt omits the dataset description from agent_description.txt.'
USE_INDEX=(plain:/index llms:/llms)
AGENT_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_agent_api openai/gpt-6.2-sol --guide-dir /llms --no-description
}
