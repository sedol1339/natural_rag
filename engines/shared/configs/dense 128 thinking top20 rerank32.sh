source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking top20 rerank32'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Dense search retrieves 32 candidates from the 128-token index. The reranker selects 20 passages for inference in thinking mode.'
USE_INDEX=('dense 128:/index')

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --rerank-candidates 32 --rerank-model "$RERANKER"
}
