source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking top20 merged docs embed'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference uses the dedicated 128-token embedding index with the same thinking, top-20, and 6500-token whole-document settings as the Dense Docs control.'
USE_INDEX=('dense 128 embed index:/index' plain:/plain)
INFER_ARGS=(--answer-timeout 300)

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --merge-overlap-from /plain --merge-doc-max-tokens 6500
}
