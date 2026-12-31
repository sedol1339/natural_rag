source engines/shared/run.sh || return
CONFIG_NAME='agentB dense+ thinking plus2 bm25 one tool round final schemas'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Inference: Same retrieval and one-round tool budget as agentB dense+ thinking plus2 bm25 one tool round, with identical tool schemas included in the forced final request using tool_choice=none.'
USE_INDEX=(plain:/index 'dense:/dense' bm25:/bm25)

run_rest_api() {
  local AGENT_MAX_STEPS=2
  local LLM_CONTEXT_SIZE=${LLM_CONTEXT_SIZE:-65536}
  run_agent_api thinking --additional-system-prompt 'Before providing the final answer, perform 2–3 additional search iterations using several terms related to the question and the answer to gain a more comprehensive picture; then, reflect once more before formulating your response.' \
    --max-completion-tokens 8000 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model "$RERANKER" --keep-final-tool-schemas
}
