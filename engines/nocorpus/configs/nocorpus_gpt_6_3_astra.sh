CONFIG_NAME=nocorpus_gpt_6_3_astra

run_rest_api() {
  local api_key=${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  OPENAI_API_KEY="$api_key" start_engine --llm-model openai/gpt-6.3-astra
}
