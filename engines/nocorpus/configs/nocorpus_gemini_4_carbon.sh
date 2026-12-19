CONFIG_NAME=nocorpus_gemini_4_carbon

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_models openrouter google/gemini-4-carbon || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model google/gemini-4-carbon \
    --max-completion-tokens 8192
}
