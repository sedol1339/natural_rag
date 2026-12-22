source engines/shared/run.sh || return
CONFIG_NAME=dense_512_rocsub
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing: ROCsub stands for Reasoning Over Corpus with Subagents. Over 8 sessions, Kimi K3 explores the corpus with Bash and BM25, anticipates user questions and aims to delegate 20 tasks per session to local Qwen3.6-35B-A3B subagents. They extract facts from assigned files or search for sources independently. Kimi builds on previous sessions to write searchable summaries and an llms.txt guide. This configuration reuses the combined index of original documents and ROCsub summaries.
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks. The answer model receives these chunks without llms.txt or reranking.'
USE_INDEX=(agent_comb_rocsub_bash_thinking_bm25:/index)

run_rest_api() {
  run_retrieval dense 512
}
