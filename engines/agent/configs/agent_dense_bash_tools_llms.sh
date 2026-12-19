source "${BASH_SOURCE[0]%/*}/agent_dense_bash_tools.sh" || return
CONFIG_NAME=agent_dense_bash_tools_llms

run_rest_api() {
  run_bash_tools 10 "${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}" "${AGENT_GUIDE_STEPS:-32}"
}
