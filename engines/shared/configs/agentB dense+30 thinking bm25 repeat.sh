source engines/shared/run.sh || return
CONFIG_NAME='agentB dense+30 thinking bm25 repeat'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto, max 4,096 tokens per step).
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 100 chunks. RRF (k=60) merges the rankings. The reranker selects the top 30 from the first 100 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index 'dense:/dense' bm25:/bm25)

run_rest_api() {
  run_agent_api thinking --max-completion-tokens 4096 --bm25-search --dense-top-k 30 --bm25-dir /bm25 --rerank-candidates 100 --rerank-model "$RERANKER"
}
