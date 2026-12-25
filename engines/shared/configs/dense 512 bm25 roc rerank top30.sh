source engines/shared/run.sh || return
CONFIG_NAME='dense 512 bm25 roc rerank top30'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Indexing: The heavy indexing model generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions. Both original documents and summaries are indexed in BM25 and vector indexes.
Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 100 chunks. RRF (k=60) merges the rankings. The reranker selects the top 30 from the first 100 results.'
USE_INDEX=(plain:/index roc:/roc)
REPLACE_INDEX=1

run_rest_api() {
  local args=()
  if [[ $INDEX_MODE == replace ]]; then
    args=(--plain-dir /index --roc-dir /roc)
  fi
  run_retrieval dense 512 --build-bm25 --rerank-candidates 100 --top-k 30 --rerank-model "$RERANKER" "${args[@]}"
}
