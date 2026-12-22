source engines/shared/run.sh || return
CONFIG_NAME=agent_comb_bash_thinking
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking enabled decides when to use Bash to explore the corpus (tool_choice=auto).
Dense retrieval (gte-multilingual-base, cosine similarity) and BM25 each retrieve 30 chunks (512-token chunks, 64-token overlap). Reciprocal rank fusion (RRF, k=60) combines the rankings. Qwen3-Reranker-0.6B reranks the top 30 candidates and selects 10 for the context.
The agent can generate up to 4,096 tokens per step.'
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)

run_rest_api() {
  run_agent_api thinking --max-completion-tokens 4096 --dense-top-k 10 --bm25-dir /bm25 --rerank-model Qwen3-Reranker-0.6B
}
