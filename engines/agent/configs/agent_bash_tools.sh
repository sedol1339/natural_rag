CONFIG_NAME=agent_bash_tools
source engines/agent/run.sh

run_rest_api() {
  run_bash_tools
}

run_bash_tools() {
  local top_k=${1:-} dense_args=()
  local llm=Qwen3.6-35B-A3B
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16-tools || return
  if [[ -n $top_k ]]; then
    serve_models vllm gte-multilingual-base-FP16 || return
    dense_args=(--dense-top-k "$top_k" --embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base)
  fi
  run_agent_api bash "$llm" --require-first-tool "${dense_args[@]}"
}
