CONFIG_NAME=nocorpus_gpt_6_luna
CONFIG_DESCRIPTION='Model (inference): GPT-6 Luna
Inference: No corpus access. The system prompt includes agent_description.txt when available.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  serve_models openrouter openai/gpt-6-luna || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model openai/gpt-6-luna
}
