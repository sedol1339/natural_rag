source engines/shared/run.sh || return
CONFIG_NAME='longcontext prose 128 thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Up to 128 cl100k tokens of prose from each document. Sort documents by title and put the question last. Thinking enabled. No generated guide.'
USE_INDEX=(plain:/index)

run_rest_api() {
  run_longcontext_api post thinking --document-view prose --document-tokens 128
}
