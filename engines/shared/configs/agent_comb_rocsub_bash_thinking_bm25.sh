source engines/shared/run.sh || return
CONFIG_NAME=agent_comb_rocsub_bash_thinking_bm25
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents for ROCsub
Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Indexing: Build dense and BM25 indexes over originals and ROCsub documents in docs/autosummary_*.
Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto, max 4,096 tokens per step).
- ROCsub llms.txt precedes retrieved passages in every question.
- BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results.
- BM25 search tool for follow-up queries (default top 5, max 10).'
USE_INDEX=(rocsub:/rocsub)
REPLACE_INDEX=1

run_rest_api() {
  if [[ $INDEX_MODE == replace ]]; then
    prepare_rest_api "${SHARED_IMAGE:-natural-rag-shared}" || return
    serve_models vllm gte-multilingual-base-FP16 || return
    start_engine --adapter agent --mode plain --tools bash --rocsub-dir /rocsub \
      --embed-base-url "$LLM_PROXY_URL/v1" --embed-model gte-multilingual-base
  else
    local AGENT_DENSE_DIR=/index
    run_agent_api thinking --max-completion-tokens 4096 --bm25-search --dense-top-k 10 \
      --bm25-dir /index/index --rerank-model Qwen3-Reranker-0.6B --guide-dir /index
  fi
}
