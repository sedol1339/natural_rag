# Подключайте через source после runs/common.sh и runs/set_paths.sh.

start_judge() {
  local model=${JUDGE_MODEL_NAME:-google/gemini-3-flash-preview}
  serve_model openrouter "$model" || return
  JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --api-key local --judge-model "$model" --concurrency 1)
}

start_judge
