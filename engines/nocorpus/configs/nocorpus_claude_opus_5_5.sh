CONFIG_NAME=nocorpus_claude_opus_5_5

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_models openrouter anthropic/claude-opus-5.5 || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model anthropic/claude-opus-5.5 \
    --max-completion-tokens 8192
}
