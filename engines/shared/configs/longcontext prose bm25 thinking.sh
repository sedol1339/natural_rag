source engines/shared/run.sh || return
CONFIG_NAME='longcontext prose bm25 thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Prose paragraphs from every document with the top five BM25 passages from the original documents. Sort documents by title and put the question last. Thinking enabled. No generated guide.'
USE_INDEX=(plain:/index bm25:/bm25)

run_rest_api() {
  run_longcontext_api post thinking --document-view prose --bm25-dir /bm25 --bm25-top-k 5
}
