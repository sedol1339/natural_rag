CONFIG_NAME=dense_512

run_rest_api() {
  run_dense 512
}

run_dense() {
  local chunk_size=$1 reranker=${2:-}
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  local -a rerank_args=()
  prepare_rest_api "${DENSE_IMAGE:-natural-rag-dense}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return

  if [[ -n $reranker ]]; then
    serve_models vllm "$reranker-BF16" || return
    rerank_args=(--rerank-model "$reranker")
  fi

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" --answer-model "$llm" \
    --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$embedder" \
    --chunk-size "$chunk_size" "${rerank_args[@]}" "${@:3}"
}
