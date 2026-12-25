source engines/shared/run.sh || return
CONFIG_NAME='agent grep thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Corpus agent with grep, read_file, list_files (thinking on, tool_choice=auto).'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools grep,read_file,list_files
}
