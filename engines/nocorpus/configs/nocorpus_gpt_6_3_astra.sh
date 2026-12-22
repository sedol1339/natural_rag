CONFIG_NAME=nocorpus_gpt_6_3_astra
CONFIG_DESCRIPTION='GPT-6.3 Astra answers the question without access to corpus documents. If the dataset includes agent_description.txt, the model receives its contents as a system message.
The model can generate up to 8,192 tokens per answer.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_models openrouter openai/gpt-6.3-astra || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model openai/gpt-6.3-astra \
    --max-completion-tokens 8192
}
