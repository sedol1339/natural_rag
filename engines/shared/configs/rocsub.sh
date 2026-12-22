source engines/shared/run.sh || return
CONFIG_NAME=rocsub
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Indexing: ROCsub stands for Reasoning Over Corpus with Subagents. Over 8 sessions, Kimi K3 explores the corpus with Bash and BM25, anticipates user questions and aims to delegate 20 tasks per session to local Qwen3.6-35B-A3B subagents. They extract facts from assigned files or search for sources independently. Kimi builds on previous sessions to write searchable summaries and an llms.txt guide.'
INDEX_ONLY=1

run_rest_api() {
  local AGENT_ROC_ITERATIONS=${AGENT_ROC_ITERATIONS:-8}
  local AGENT_GUIDE_STEPS=${AGENT_GUIDE_STEPS:-64}
  run_corpus_index rocsub
}
