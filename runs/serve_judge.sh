# Source after runs/common.sh and runs/set_paths.sh. Set JUDGE_PRESET to override the default.
judge_settings=$(python -m natural_rag.judge_presets ${JUDGE_PRESET:+"$JUDGE_PRESET"}) || return
JUDGE_PRESET=${judge_settings%%$'\n'*}
JUDGE_MODEL_NAME=${judge_settings#*$'\n'}
unset judge_settings
serve_models openrouter "$JUDGE_MODEL_NAME" || return
JUDGE_ARGS=(--base-url "$LLM_PROXY_URL/v1" --judge-preset "$JUDGE_PRESET" --concurrency 1)
