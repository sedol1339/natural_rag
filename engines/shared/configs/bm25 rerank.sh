source engines/shared/run.sh || return
CONFIG_NAME='bm25 rerank'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference: BM25 search (512-token chunks, overlap 64) retrieves the top 30 chunks. The reranker selects the top 10.'
USE_INDEX=(bm25:/index)

run_rest_api() {
  run_retrieval bm25 512 --rerank-model "$RERANKER"
}
