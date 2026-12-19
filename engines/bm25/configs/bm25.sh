CONFIG_NAME=bm25

run_rest_api() {
  run_bm25
}

run_bm25() {
  local reranker=${1:-}
  local llm=Qwen3.6-35B-A3B
  local -a rerank_args=()
  prepare_rest_api "${BM25_IMAGE:-natural-rag-bm25}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return

  if [[ -n $reranker ]]; then
    serve_models vllm "$reranker-BF16" || return
    rerank_args=(--rerank-model "$reranker")
  fi

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" --answer-model "$llm" \
    --chunk-size 512 --chunk-overlap 64 --top-k 10 "${rerank_args[@]}"
}
