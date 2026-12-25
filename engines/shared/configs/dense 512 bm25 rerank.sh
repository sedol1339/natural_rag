source engines/shared/run.sh || return
CONFIG_NAME='dense 512 bm25 rerank'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.'
USE_INDEX=('dense 512:/index' bm25:/bm25)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --rerank-model "$RERANKER"
}
