source engines/shared/run.sh || return
CONFIG_NAME=plain
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=0
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: Save the corpus as text files with a source catalog.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index plain
}
