source engines/shared/run.sh || return
CONFIG_NAME='agent comb bash tools bm25'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference:
- Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto, max 4,096 tokens per step).
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index 'dense 512:/dense' bm25:/bm25)

run_rest_api() {
  run_agent_api tools --require-first-tool --max-completion-tokens 4096 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model "$RERANKER"
}
