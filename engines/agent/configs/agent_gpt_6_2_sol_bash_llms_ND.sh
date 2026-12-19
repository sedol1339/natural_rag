source "${BASH_SOURCE[0]%/*}/agent_gpt_6_2_sol_bash_llms.sh" || return
CONFIG_NAME=agent_gpt_6_2_sol_bash_llms_ND

# Передавайте эти аргументы при индексации, инференсе и оценке.
AGENT_DATASET_ARGS=(--no-agent-description)
