source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_3_astra_bash_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): GPT-6.3 Astra
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (tool_choice=auto, max 4,096 tokens per step).
- The context includes llms.txt.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api openai/gpt-6.3-astra --max-completion-tokens 4096 --guide-dir /llms
}
