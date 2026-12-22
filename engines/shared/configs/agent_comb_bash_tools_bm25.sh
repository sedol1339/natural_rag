source engines/shared/run.sh || return
CONFIG_NAME=agent_comb_bash_tools_bm25
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking disabled uses Bash to explore the corpus. The first step requires a tool call (tool_choice=required).
Dense retrieval (gte-multilingual-base, cosine similarity) and BM25 each retrieve 30 chunks (512-token chunks, 64-token overlap). Reciprocal rank fusion (RRF, k=60) combines the rankings. Qwen3-Reranker-0.6B reranks the top 30 candidates and selects 10 for the context.
The agent can use the search tool to run additional BM25 queries of its own (5 chunks by default, up to 10, no reranking).
The agent can generate up to 4,096 tokens per step.'
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)

run_rest_api() {
  run_agent_api tools --require-first-tool --max-completion-tokens 4096 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model Qwen3-Reranker-0.6B
}
