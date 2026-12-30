source engines/shared/run.sh || return
CONFIG_NAME='dense thinking top5'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference uses thinking mode over the top 5 results from the 512-token dense index.'
USE_INDEX=(dense:/index)

run_rest_api() {
  run_retrieval dense 512 --llm-mode thinking --top-k 5
}
