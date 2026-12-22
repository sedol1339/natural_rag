source engines/shared/run.sh || return
CONFIG_NAME=agent_qwen3_5_9b_bash_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): Qwen3.5-9B
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (tool_choice=auto).
- The context includes llms.txt.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api qwen/qwen3.5-9b --guide-dir /llms
}
