CONFIG_NAME=agent_dense_grep_tools_llms
source engines/agent/run.sh

run_rest_api() {
  run_agent_api tools --tools grep,read_file,list_files --require-first-tool --dense-top-k 10 --guide
}
