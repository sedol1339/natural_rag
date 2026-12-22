source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_tools_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): Qwen3.6-35B-A3B
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto).
- The context includes llms.txt.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api tools --require-first-tool --guide-dir /llms
}
