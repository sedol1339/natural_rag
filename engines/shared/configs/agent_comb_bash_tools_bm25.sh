source engines/shared/run.sh || return
CONFIG_NAME=agent_comb_bash_tools_bm25
USE_INDEX=(plain:/index dense_512:/dense bm25:/bm25)

run_rest_api() {
  run_agent_api tools --require-first-tool --max-completion-tokens 4096 --bm25-search --dense-top-k 10 --bm25-dir /bm25 --rerank-model Qwen3-Reranker-0.6B
}
