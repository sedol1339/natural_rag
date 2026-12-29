source engines/shared/run.sh || return
CONFIG_NAME='dense bm25 rrf top10'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 100 chunks. RRF (k=60) selects 10 chunks for the answer.'
USE_INDEX=('dense:/index' bm25:/bm25)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --rrf-candidates 100 --top-k 10
}
