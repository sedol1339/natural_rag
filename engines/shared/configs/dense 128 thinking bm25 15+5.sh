source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking bm25 15+5'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference uses thinking mode over the first 15 dense hits and up to five unique BM25 hits. Further dense hits fill any remaining slots.'
USE_INDEX=('dense 128:/index' 'bm25 128:/bm25')

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --bm25-dir /bm25 --bm25-supplement 5
}
