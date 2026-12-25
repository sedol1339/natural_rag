source engines/shared/run.sh || return
CONFIG_NAME=llms
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=0
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: A single Bash session generates llms.txt (max 9,000 characters).'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index llms
}
