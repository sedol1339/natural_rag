source engines/shared/run.sh || return
CONFIG_NAME=agent_qwen3_5_9b_bash_llms
CONFIG_DESCRIPTION='An agent powered by Qwen3.5-9B uses Bash to explore the corpus (tool_choice=auto).
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api qwen/qwen3.5-9b --guide-dir /llms
}
