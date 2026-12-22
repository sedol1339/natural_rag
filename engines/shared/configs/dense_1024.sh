source engines/shared/run.sh || return
CONFIG_NAME=dense_1024
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Inference: Vector search (1024-token chunks, overlap 64) retrieves the top 10 chunks.'

run_rest_api() {
  run_retrieval dense 1024
}
