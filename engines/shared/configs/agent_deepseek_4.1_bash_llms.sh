source engines/shared/run.sh || return
CONFIG_NAME=agent_deepseek_4.1_bash_llms
CONFIG_DESCRIPTION='An agent powered by DeepSeek V4.1 Flash 1017 uses Bash to explore the corpus (tool_choice=auto).
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api deepseek/deepseek-v4.1-flash-1017 --guide-dir /llms
}
