CONFIG_NAME=agent_dense_bash_tools_roc
source engines/agent/run.sh

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10 --guide --roc
}
