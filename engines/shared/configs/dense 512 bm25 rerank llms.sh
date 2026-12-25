source engines/shared/run.sh || return
CONFIG_NAME='dense 512 bm25 rerank llms'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Indexing: A single Bash session generates llms.txt.
Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results. The context includes llms.txt.'
USE_INDEX=('dense 512:/index' bm25:/bm25 llms:/llms)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --guide-dir /llms --rerank-model "$RERANKER"
}
