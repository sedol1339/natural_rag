source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking top20 merged docs warm smoke b'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
WARM_QWEN4_DENSE=1
CONFIG_DESCRIPTION='Inference uses thinking mode over the top 20 results from the 128-token dense index, merging overlapping passages and including complete source documents within a 6500-token prompt budget. Warm model lifecycle smoke B.'
USE_INDEX=('dense 128:/index' plain:/plain)

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --merge-overlap-from /plain --merge-doc-max-tokens 6500
}
