CONFIG_NAME=nocorpus_gpt_6_2_sol

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  serve_model openrouter openai/gpt-6.2-sol || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model openai/gpt-6.2-sol
}
