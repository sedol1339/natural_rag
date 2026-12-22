source engines/shared/run.sh || return
CONFIG_NAME=agent_deepseek_4.1_bash_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): DeepSeek V4.1 Flash 1017
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (tool_choice=auto).
- The context includes llms.txt.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api deepseek/deepseek-v4.1-flash-1017 --guide-dir /llms
}
