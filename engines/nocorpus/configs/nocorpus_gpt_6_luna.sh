CONFIG_NAME=nocorpus_gpt_6_luna
CONFIG_DESCRIPTION='GPT-6 Luna answers the question without access to corpus documents. If the dataset includes agent_description.txt, the model receives its contents as a system message.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  serve_models openrouter openai/gpt-6-luna || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model openai/gpt-6-luna
}
