source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking neighbors'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference uses thinking mode over the first ten dense hits, adjacent chunks around the first five hits, and further ranked hits to fill twenty slots.'
USE_INDEX=('dense 128:/index')

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --expand-neighbors
}
