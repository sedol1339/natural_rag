source engines/shared/run.sh || return
CONFIG_NAME='dense 128 thinking rrf top20 merged docs'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Thinking over 128-token dense and BM25 rankings fused with RRF (depth 20 per retriever, k=60), retaining up to 20 hits for overlap merging and whole-document expansion within the 6500-token prompt budget.'
USE_INDEX=('dense 128:/index' 'bm25 128:/bm25' plain:/plain)
INFER_ARGS=(--answer-timeout 300)

run_rest_api() {
  run_retrieval dense 128 --llm-mode thinking --top-k 20 --bm25-dir /bm25 \
    --merge-overlap-from /plain --merge-doc-max-tokens 6500
}
