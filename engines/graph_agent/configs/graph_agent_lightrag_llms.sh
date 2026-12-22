CONFIG_NAME=graph_agent_lightrag_llms
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking disabled searches the LightRAG graph for entities and relationships and reads node descriptions, edge descriptions, and source chunks. The first step requires a tool call (tool_choice=required).
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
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
