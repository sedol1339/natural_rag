source engines/shared/run.sh || return
CONFIG_NAME='agentG prose thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Prose from the source corpus before the question, with grep, read_file, and list_files available to check evidence. Thinking enabled.'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_agent_api thinking --tools grep,read_file,list_files --corpus-prefix prose
}
