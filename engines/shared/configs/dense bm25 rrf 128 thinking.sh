source engines/shared/run.sh || return
CONFIG_NAME='dense bm25 rrf 128 thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: RRF (k=60) selects 10 passages from the top 100 results per source (BM25 and vector search). 128-token chunks with 64-token overlap. Answer with thinking enabled.'
USE_INDEX=('dense 128:/index' 'bm25 128 thinking:/bm25')

run_rest_api() {
  run_retrieval_mode thinking dense 128 --bm25-dir /bm25 --rrf-candidates 100 --top-k 10
}
