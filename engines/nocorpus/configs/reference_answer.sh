CONFIG_NAME=reference_answer
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=0
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Returns the first non-empty reference answer without calling a model.'
INFER_ARGS=(--answer-input reference_answer)

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  start_engine --answer-input reference_answer
}
