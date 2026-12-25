source engines/shared/run.sh || return
CONFIG_NAME=dense_512_ND_llms
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: A single Bash session generates llms.txt.
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks. The context includes llms.txt. The prompt omits agent_description.txt.'
USE_INDEX=(dense_512:/index llms:/llms)
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --guide-dir /llms --no-description
}
