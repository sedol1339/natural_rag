CONFIG_NAME=agent_dense_grep_tools_llms
source engines/agent/run.sh

run_rest_api() {
  local llm=Qwen3.6-35B-A3B
  local guide_model=${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}
  local guide_steps=${AGENT_GUIDE_STEPS:-32}
  prepare_rest_api "${AGENT_IMAGE:-natural-rag-agent}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16-tools || return
  serve_models vllm gte-multilingual-base-FP16 || return
  serve_models openrouter "$guide_model" || return
  run_agent_api grep,read_file,list_files "$llm" --require-first-tool \
    --dense-top-k 10 --embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base \
    --guide-steps "$guide_steps" --guide-model "$guide_model"
}
