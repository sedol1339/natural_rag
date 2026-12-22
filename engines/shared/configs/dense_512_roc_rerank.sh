source engines/shared/run.sh || return
CONFIG_NAME=dense_512_roc_rerank
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
Dense retrieval selects 30 chunks by cosine similarity between gte-multilingual-base embeddings (512-token chunks, 64-token overlap). Qwen3-Reranker-0.6B reranks them and selects the top 10 for the context.
Retrieval covers the original documents and topic summaries that Kimi K3 wrote over 20 consecutive Bash sessions. The context excludes llms.txt.'
USE_INDEX=(plain:/index roc:/roc)
REPLACE_INDEX=1

run_rest_api() {
  local args=()
  if [[ $INDEX_MODE == replace ]]; then
    args=(--plain-dir /index --roc-dir /roc)
  fi
  run_retrieval dense 512 --rerank-model Qwen3-Reranker-0.6B "${args[@]}"
}
