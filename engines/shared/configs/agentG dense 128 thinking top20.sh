source engines/shared/run.sh || return
CONFIG_NAME='agentG dense 128 thinking top20'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Agent G with thinking and automatic tool choice, seeded with up to 20 raw hits from the 128-token dense index.'
USE_INDEX=(plain:/index 'dense 128:/dense')

run_rest_api() {
  run_agent_api thinking --tools grep,read_file,list_files --dense-top-k 20 --chunk-size 128 --chunk-overlap 64
}
