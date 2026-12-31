source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking top20 merged sections'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference uses thinking mode over the top 20 results from the 128-token dense index, merging overlapping passages and completing CommonMark sections before trying full documents within a 6500-token prompt budget.'
USE_INDEX=('dense 128:/index' plain:/plain)

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --merge-overlap-from /plain --merge-doc-max-tokens 6500 --merge-doc-sections-first
}
