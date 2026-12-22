source engines/shared/run.sh || return
CONFIG_NAME=bm25_rocsub
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Model (inference): Qwen3.6-35B-A3B
Indexing: Reuse the combined index over originals and ROCsub summaries.
Inference: BM25 search (512-token chunks, overlap 64) retrieves the top 10 chunks.'
USE_INDEX=(agent_comb_rocsub_bash_thinking_bm25:/index)

run_rest_api() {
  run_retrieval bm25 512
}
