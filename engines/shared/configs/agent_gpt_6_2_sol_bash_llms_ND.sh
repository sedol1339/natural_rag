source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_2_sol_bash_llms_ND
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): GPT-6.2 Sol
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (tool_choice=auto).
- The context includes llms.txt. The prompt omits agent_description.txt.'
USE_INDEX=(plain:/index llms:/llms)
AGENT_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_agent_api openai/gpt-6.2-sol --guide-dir /llms --no-description
}
