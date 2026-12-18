# Подключайте через source после runs/common.sh и runs/set_paths.sh.

JUDGE_MODEL_NAME=openai/gpt-6-luna
serve_model openrouter "$JUDGE_MODEL_NAME" || return
JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --api-key local --judge-model "$JUDGE_MODEL_NAME" --concurrency 1)
