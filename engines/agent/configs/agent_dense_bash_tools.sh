source "${BASH_SOURCE[0]%/*}/agent_bash_tools.sh" || return
CONFIG_NAME=agent_dense_bash_tools

run_rest_api() {
  run_bash_tools 10
}
