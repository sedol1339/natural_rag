source engines/shared/run.sh || return
CONFIG_NAME=agent_dense_bash_tools_llms
USE_INDEX=(plain:/index dense_512:/dense llms:/llms)

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10 --guide-dir /llms
}
