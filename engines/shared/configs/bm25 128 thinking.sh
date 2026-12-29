source engines/shared/run.sh || return
CONFIG_NAME='bm25 128 thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: BM25 retrieves 10 passages. 128-token chunks with 64-token overlap. Answer with thinking enabled.'

run_rest_api() {
  run_retrieval_mode thinking bm25 128
}
