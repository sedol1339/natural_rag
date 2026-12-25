source engines/shared/run.sh || return
CONFIG_NAME=roc
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=0
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: The heavy indexing model generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index roc
}
