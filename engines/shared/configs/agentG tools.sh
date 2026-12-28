source engines/shared/run.sh || return
CONFIG_NAME='agentG tools'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Corpus agent with grep, read_file, list_files (thinking off, tool_choice=required on step 1, then auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api tools --tools grep,read_file,list_files --require-first-tool
}
