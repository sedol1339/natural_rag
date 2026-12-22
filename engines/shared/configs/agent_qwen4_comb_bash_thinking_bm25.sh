source engines/shared/run.sh || return
CONFIG_NAME=agent_qwen4_comb_bash_thinking_bm25
CONFIG_DESCRIPTION='Model (inference): Qwen4-35B-A3B via OpenRouter
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto, max 4,096 tokens per step).
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)

run_rest_api() {
  run_agent_api qwen/qwen4-35b-a3b --max-completion-tokens 4096 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model Qwen3-Reranker-0.6B
}
