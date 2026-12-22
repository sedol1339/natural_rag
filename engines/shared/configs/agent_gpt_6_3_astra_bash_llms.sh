source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_3_astra_bash_llms
CONFIG_DESCRIPTION='An agent powered by GPT-6.3 Astra uses Bash to explore the corpus (tool_choice=auto).
The agent can generate up to 4,096 tokens per step.
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api openai/gpt-6.3-astra --max-completion-tokens 4096 --guide-dir /llms
}
