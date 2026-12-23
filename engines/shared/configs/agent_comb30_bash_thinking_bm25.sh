source engines/shared/run.sh || return
CONFIG_NAME=agent_comb30_bash_thinking_bm25
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto, max 4,096 tokens per step).
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 100 chunks. RRF (k=60) merges the rankings. The reranker selects the top 30 from the first 100 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)

run_rest_api() {
  run_agent_api thinking --max-completion-tokens 4096 --bm25-search --dense-top-k 30 --bm25-dir /bm25 --rerank-candidates 100 --rerank-model Qwen3-Reranker-0.6B
}
