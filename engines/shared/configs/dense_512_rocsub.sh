source engines/shared/run.sh || return
CONFIG_NAME=dense_512_rocsub
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing: Reuse the combined index over originals and ROCsub summaries.
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks.'
USE_INDEX=(agent_comb_rocsub_bash_thinking_bm25:/index)

run_rest_api() {
  run_retrieval dense 512
}
