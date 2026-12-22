source engines/shared/run.sh || return
CONFIG_NAME=agent_bash_thinking_llms
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking enabled decides when to use Bash to explore the corpus (tool_choice=auto).
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api thinking --guide-dir /llms
}
