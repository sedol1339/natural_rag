source engines/shared/run.sh || return
CONFIG_NAME='dense 128 top20'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference uses the default generation mode over the top 20 results from the 128-token dense index.'
USE_INDEX=('dense 128:/index')

run_rest_api() {
  run_retrieval dense 128 --top-k 20
}
