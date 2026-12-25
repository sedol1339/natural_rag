CONFIG_NAME='graph agent lightrag'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: LightRAG builds the graph.
Inference: An agent uses tools to run local and global searches on the LightRAG graph, look up nodes and edges, and retrieve source chunks (thinking off, tool_choice=required on step 1, then auto).'
USE_INDEX=('lightrag hybrid:/index')

run_rest_api() {
  local SANDBOXES=
  prepare_rest_api "${GRAPH_AGENT_IMAGE:-natural-rag-graph-agent}" || return
  serve_llm "$INFERENCE_LLM" tools || return
  serve_models vllm "$EMBEDDER-FP16" || return
  start_engine --llm-model "$INFERENCE_LLM" \
    --prompt-preset lightrag \
    --tools graph_local,graph_global,graph_read_node,graph_read_edge,graph_read_node_chunks \
    --openai-base-url "$LLM_PROXY_URL/v1" --embed-base-url "$LLM_PROXY_URL/v1" \
    --max-steps "${AGENT_MAX_STEPS:-16}" --max-calls "${AGENT_MAX_CALLS:-24}"
}
