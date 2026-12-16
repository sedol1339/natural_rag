CONFIG_NAME=nocorpus_gpt_6_2_sol

run_rest_api() {
  local api_key=${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  OPENAI_API_KEY="$api_key" start_engine --llm-model openai/gpt-6.2-sol
}
