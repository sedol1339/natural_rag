source engines/shared/run.sh || return
CONFIG_NAME='dense 512 bm25 rocsub rerank llms'
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=1
CONFIG_DESCRIPTION='Indexing: ROCsub stands for Reasoning Over Corpus with Subagents. Over 8 sessions, the heavy indexing model explores the corpus with Bash and BM25, anticipates user questions and aims to delegate 20 tasks per session to subagents using the light indexing model. They extract facts from assigned files or search for sources independently. The model builds on previous sessions to write searchable summaries and an llms.txt guide. This configuration reuses the combined index of original documents and ROCsub summaries.
Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results. The context uses only the llms.txt guide generated in a separate session by the standalone llms configuration.'
USE_INDEX=('agent comb rocsub bash thinking bm25:/index' llms:/llms)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /index/index --guide-dir /llms --rerank-model "$RERANKER"
}
