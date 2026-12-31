source engines/shared/run.sh || return
CONFIG_NAME='agentB dense+ thinking plus2 bm25 one tool round'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference: Corpus agent with Bash, thinking enabled, a 65,536-token default context, and up to 8,000 tokens per step. Initial retrieval fuses 30 dense and 30 BM25 hits from 512-token chunks with 64-token overlap, then reranks the top 30 and keeps 10. The agent can use BM25 and retains the plus2 search instruction. It can use tools in its first model call, with the second call reserved for the final answer.'
USE_INDEX=(plain:/index 'dense:/dense' bm25:/bm25)

run_rest_api() {
  local AGENT_MAX_STEPS=2
  local LLM_CONTEXT_SIZE=${LLM_CONTEXT_SIZE:-65536}
  run_agent_api thinking --additional-system-prompt 'Before providing the final answer, perform 2–3 additional search iterations using several terms related to the question and the answer to gain a more comprehensive picture; then, reflect once more before formulating your response.' \
    --max-completion-tokens 8000 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model "$RERANKER"
}
