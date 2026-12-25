source engines/shared/run.sh || return
CONFIG_NAME='dense 1024'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Vector search (1024-token chunks, overlap 64) retrieves the top 10 chunks.'

run_rest_api() {
  run_retrieval dense 1024
}
