source engines/shared/run.sh || return
CONFIG_NAME=agent_grep_thinking
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Inference: Corpus agent with grep, read_file, list_files (thinking on, tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools grep,read_file,list_files
}
