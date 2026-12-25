source engines/shared/run.sh || return
CONFIG_NAME='dense 512 ND'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks. The prompt omits agent_description.txt.'
USE_INDEX=('dense 512:/index')
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --no-description
}
