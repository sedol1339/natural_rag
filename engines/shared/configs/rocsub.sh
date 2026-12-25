source engines/shared/run.sh || return
CONFIG_NAME=rocsub
USE_INDEXING_LLM=1
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=0
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: ROCsub stands for Reasoning Over Corpus with Subagents. Over 8 sessions, the heavy indexing model explores the corpus with Bash and BM25, anticipates user questions and aims to delegate 20 tasks per session to subagents using the light indexing model. They extract facts from assigned files or search for sources independently. The model builds on previous sessions to write searchable summaries and an llms.txt guide.'
INDEX_ONLY=1

run_rest_api() {
  local AGENT_ROC_ITERATIONS=${AGENT_ROC_ITERATIONS:-8}
  local AGENT_GUIDE_STEPS=${AGENT_GUIDE_STEPS:-64}
  run_corpus_index rocsub
}
