CONFIG_NAME=graph_agent_lightrag_llms
USE_INDEX=(lightrag_hybrid:/index llms:/llms)

run_rest_api() {
  local SANDBOXES=
  prepare_rest_api "${GRAPH_AGENT_IMAGE:-natural-rag-graph-agent}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16-tools || return
  serve_models vllm gte-multilingual-base-FP16 || return
  start_engine --guide-dir /llms --llm-model Qwen3.6-35B-A3B \
    --prompt-preset lightrag \
    --tools graph_local,graph_global,graph_read_node,graph_read_edge,graph_read_node_chunks \
    --openai-base-url "$LLM_PROXY_URL/v1" --embed-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}"
}
