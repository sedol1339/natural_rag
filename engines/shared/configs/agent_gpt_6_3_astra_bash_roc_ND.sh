source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_3_astra_bash_roc_ND
CONFIG_DESCRIPTION='An agent powered by GPT-6.3 Astra uses Bash to explore the corpus (tool_choice=auto).
The context includes llms.txt. The agent can use Bash to read topic summaries in /corpus/roc and check them against the original documents. Kimi K3 wrote the guide in one Bash session and the summaries over the next 20 sessions.
The agent can generate up to 4,096 tokens per step.
The answer prompt omits the dataset description from agent_description.txt.'
USE_INDEX=(plain:/index roc:/roc)
AGENT_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_agent_api openai/gpt-6.3-astra --max-completion-tokens 4096 --guide-dir /roc --roc --no-description
}
