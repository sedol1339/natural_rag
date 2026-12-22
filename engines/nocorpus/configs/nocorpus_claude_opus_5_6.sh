CONFIG_NAME=nocorpus_claude_opus_5_6
CONFIG_DESCRIPTION='Model (inference): Claude Opus 5.6
Inference: No corpus access. The system prompt includes agent_description.txt when available. Max 8,192 output tokens.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_models openrouter anthropic/claude-opus-5.6 || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model anthropic/claude-opus-5.6 \
    --max-completion-tokens 8192
}
