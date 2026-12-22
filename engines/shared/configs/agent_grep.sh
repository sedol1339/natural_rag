source engines/shared/run.sh || return
CONFIG_NAME=agent_grep
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking enabled uses grep to search the corpus, read_file to read files, and list_files to browse directories (tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools grep,read_file,list_files
}
