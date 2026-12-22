source engines/shared/run.sh || return
CONFIG_NAME=dense_512_ND_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks. The context includes llms.txt. The prompt omits agent_description.txt.'
USE_INDEX=(dense_512:/index llms:/llms)
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --guide-dir /llms --no-description
}
