CONFIG_NAME=agent_gigachat_grep
source engines/agent/run.sh

run_rest_api() {
  run_agent_api grep,read_file,list_files
}
