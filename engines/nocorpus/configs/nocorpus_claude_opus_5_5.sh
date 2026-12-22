CONFIG_NAME=nocorpus_claude_opus_5_5
CONFIG_DESCRIPTION='Claude Opus 5.5 answers the question without access to corpus documents. If the dataset includes agent_description.txt, the model receives its contents as a system message.
The model can generate up to 8,192 tokens per answer.'

run_rest_api() {
  prepare_rest_api "${NOCORPUS_IMAGE:-natural-rag-nocorpus}" || return
  # OpenRouter checks the maximum request cost against the account balance.
  serve_models openrouter anthropic/claude-opus-5.5 || return
  start_engine --openai-base-url "$LLM_PROXY_URL/v1" --llm-model anthropic/claude-opus-5.5 \
    --max-completion-tokens 8192
}
