source engines/shared/run.sh || return
CONFIG_NAME='agent comb bash thinking plus bm25'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto, max 8,000 tokens per step, default context 65,536 tokens).
- Extended system prompt asks for targeted follow-up searches, source verification and coverage of every part of the question.
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index 'dense 512:/dense' bm25:/bm25)

run_rest_api() {
  local LLM_CONTEXT_SIZE=${LLM_CONTEXT_SIZE:-65536}
  run_agent_api thinking --thorough-search --max-completion-tokens 8000 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model "$RERANKER"
}
