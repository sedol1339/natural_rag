CONFIG_NAME=agent_python
source engines/agent/run.sh

run_rest_api() {
  local llm=Qwen3.6-35B-A3B
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16-thinking || return
  run_agent_api bash,python "$llm"
}
