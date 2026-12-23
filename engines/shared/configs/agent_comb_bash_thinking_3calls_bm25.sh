source engines/shared/run.sh || return
CONFIG_NAME=agent_comb_bash_thinking_3calls_bm25
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Inference:
- Corpus agent with Bash (thinking on, at least 3 tool calls before answering, max 8,000 tokens per step).
- Per-question HTTP 5xx errors are recorded as empty answers and inference continues.
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)
INFER_ARGS=(--continue-on-answer-error)

run_rest_api() {
  run_agent_api thinking --min-calls 3 --max-completion-tokens 8000 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model Qwen3-Reranker-0.6B
}
