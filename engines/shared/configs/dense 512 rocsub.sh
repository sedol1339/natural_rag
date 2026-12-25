source engines/shared/run.sh || return
CONFIG_NAME='dense 512 rocsub'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: ROCsub stands for Reasoning Over Corpus with Subagents. Over 8 sessions, the heavy indexing model explores the corpus with Bash and BM25, anticipates user questions and aims to delegate 20 tasks per session to subagents using the light indexing model. They extract facts from assigned files or search for sources independently. The model builds on previous sessions to write searchable summaries and an llms.txt guide. This configuration reuses the combined index of original documents and ROCsub summaries.
Inference: Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks. The answer model receives these chunks without llms.txt or reranking.'
USE_INDEX=('agent comb rocsub bash thinking bm25:/index')

run_rest_api() {
  run_retrieval dense 512
}
