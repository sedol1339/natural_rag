CONFIG_NAME=dense_512

run_rest_api() {
  run_dense 512
}

run_dense() {
  local chunk_size=$1 reranker=${2:-}
  local llm=Qwen3.6-35B-A3B embedder=gte-multilingual-base
  local SANDBOXES= SANDBOX_TOOLS=bash guide=
  local -a rerank_args=() guide_args=()
  local -a extra_args=("${@:3}")
  prepare_rest_api "${DENSE_IMAGE:-natural-rag-dense}" || return
  serve_models vllm Qwen3.6-35B-A3B-BF16 || return
  serve_models vllm gte-multilingual-base-FP16 || return

  if [[ -n $reranker ]]; then
    serve_models vllm "$reranker-BF16" || return
    rerank_args=(--rerank-model "$reranker")
  fi

  if [[ ${extra_args[0]:-} == --guide ]]; then
    guide=${AGENT_GUIDE_MODEL:-moonshotai/kimi-k3}
    serve_models openrouter "$guide" || return
    SANDBOXES=read
    guide_args=(--guide-model "$guide" --guide-steps "${AGENT_GUIDE_STEPS:-32}")
    extra_args=("${extra_args[@]:1}")
  fi

  start_engine \
    --openai-base-url "$LLM_PROXY_URL/v1" --answer-model "$llm" \
    --embed-base-url "$LLM_PROXY_URL/v1" --embed-model "$embedder" \
    --chunk-size "$chunk_size" "${rerank_args[@]}" "${guide_args[@]}" "${extra_args[@]}"
}
