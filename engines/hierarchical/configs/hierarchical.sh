CONFIG_NAME=hierarchical
CONFIG_DESCRIPTION='Model (indexing): Qwen3.6-35B-A3B
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing: Build a record tree and embed titles, summaries, text, and keywords.
Inference: Select the top 15 nodes by maximum field cosine similarity. Include all ancestors, then add children until the selection reaches 30 nodes.'

run_rest_api() {
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  prepare_rest_api "${HIERARCHICAL_IMAGE:-natural-rag-hierarchical}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return

  serve_models vllm gte-multilingual-base-FP16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" \
    --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$embedder" \
    --llm-model "$llm" --answer-model "$llm" \
    --max-completion-tokens 16384
}
