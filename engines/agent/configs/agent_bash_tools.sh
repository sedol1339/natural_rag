CONFIG_NAME=agent_bash_tools
source engines/agent/run.sh

run_rest_api() {
  run_bash_tools
}

run_bash_tools() {
  local top_k=${1:-} dense_args=()
  local guide_model=${2:-} guide_steps=${3:-32} guide_args=()
  local roc_iterations=${4:-}
  local llm=Qwen3.6-35B-A3B
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16-tools || return
  if [[ -n $top_k ]]; then
    serve_models vllm gte-multilingual-base-FP16 || return
    dense_args=(--dense-top-k "$top_k" --embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base)
  fi
  if [[ -n $guide_model ]]; then
    serve_models openrouter "$guide_model" || return
    guide_args=(--guide-steps "$guide_steps" --guide-model "$guide_model")
  fi
  if [[ -n $roc_iterations ]]; then
    start_roc_sandbox || { stop_rest_api 1; return 1; }
    guide_args+=(--roc-iterations "$roc_iterations")
  fi
  run_agent_api bash "$llm" --require-first-tool "${dense_args[@]}" "${guide_args[@]}"
}
