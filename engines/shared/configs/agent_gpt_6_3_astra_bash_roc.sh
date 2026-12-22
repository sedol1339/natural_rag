source engines/shared/run.sh || return
CONFIG_NAME=agent_gpt_6_3_astra_bash_roc
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): GPT-6.3 Astra
Indexing: Kimi K3 generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.
Inference:
- Corpus agent with Bash (tool_choice=auto, max 4,096 tokens per step).
- The context includes llms.txt. Summaries are available via Bash in /corpus/roc.'
USE_INDEX=(plain:/index roc:/roc)

run_rest_api() {
  run_agent_api openai/gpt-6.3-astra --max-completion-tokens 4096 --guide-dir /roc --roc
}
