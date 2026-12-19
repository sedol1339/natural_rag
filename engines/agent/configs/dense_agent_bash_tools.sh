source "${BASH_SOURCE[0]%/*}/agent_bash_tools.sh" || return
CONFIG_NAME=dense_agent_bash_tools

run_rest_api() {
  run_bash_tools 10
}
