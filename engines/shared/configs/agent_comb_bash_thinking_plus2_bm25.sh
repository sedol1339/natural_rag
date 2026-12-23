source engines/shared/run.sh || return
CONFIG_NAME=agent_comb_bash_thinking_plus2_bm25
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto, max 8,000 tokens per step, default context 65,536 tokens).
- Extended system prompt asks for 2–3 additional search iterations and reflection before answering.
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)

run_rest_api() {
  local LLM_CONTEXT_SIZE=${LLM_CONTEXT_SIZE:-65536}
  run_agent_api thinking --additional-system-prompt 'Before providing the final answer, perform 2–3 additional search iterations using several terms related to the question and the answer to gain a more comprehensive picture; then, reflect once more before formulating your response.' \
    --max-completion-tokens 8000 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model Qwen3-Reranker-0.6B
}
