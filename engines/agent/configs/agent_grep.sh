CONFIG_NAME=agent_grep
source engines/agent/run.sh

run_rest_api() {
  run_agent_api thinking --tools grep,read_file,list_files
}
