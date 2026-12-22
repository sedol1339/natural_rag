CONFIG_NAME=nocorpus_kimi_k3_1_pro
CONFIG_DESCRIPTION='Kimi K3.1 Pro answers the question without access to corpus documents. If the dataset includes agent_description.txt, the model receives its contents as a system message.
The model can generate up to 8,192 tokens per answer.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_models openrouter moonshotai/kimi-k3.1-pro || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model moonshotai/kimi-k3.1-pro \
    --max-completion-tokens 8192
}
