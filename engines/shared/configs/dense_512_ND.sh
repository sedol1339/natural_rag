source engines/shared/run.sh || return
CONFIG_NAME=dense_512_ND
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks. The prompt omits agent_description.txt.'
USE_INDEX=(dense_512:/index)
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --no-description
}
