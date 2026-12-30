source engines/shared/run.sh || return
CONFIG_NAME='bm25 128'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=0
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: Build a CPU BM25 index over 128-token chunks with 64-token overlap.'
INDEX_ONLY=1

run_rest_api() {
  prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
  start_engine --adapter bm25 --openai-base-url "$LLM_PROXY_URL/v1" --chunk-size 128 --chunk-overlap 64
}
