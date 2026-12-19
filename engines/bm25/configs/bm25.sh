CONFIG_NAME=bm25

run_rest_api() {
  local llm=Qwen3.6-35B-A3B
  prepare_rest_api "${BM25_IMAGE:-natural-rag-bm25}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" --answer-model "$llm" \
    --chunk-size 512 --chunk-overlap 64 --top-k 10
}
