CONFIG_NAME=nocorpus_gemini_4_carbon

run_rest_api() {
  local api_key=${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  OPENAI_API_KEY="$api_key" start_engine --llm-model google/gemini-4-carbon \
    --max-completion-tokens 8192
}
