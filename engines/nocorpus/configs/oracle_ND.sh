CONFIG_NAME=oracle_ND
AGENT_DATASET_ARGS=(--no-agent-description)
INFER_ARGS=(--answer-input context)
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=0
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: All annotated passages as possibly relevant context, without retrieval. The prompt omits agent_description.txt. Max 8,192 output tokens.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_llm "$INFERENCE_LLM" || return
  start_engine --answer-input context --openai-base-url "$LLM_PROXY_URL/v1" --llm-model "$INFERENCE_LLM" \
    --max-completion-tokens 8192
}
