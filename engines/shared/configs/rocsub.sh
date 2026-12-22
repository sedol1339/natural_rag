source engines/shared/run.sh || return
CONFIG_NAME=rocsub
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Indexing: 8 sessions with Bash and BM25, targeting 20 delegated searches per session. Kimi writes searchable documents and llms.txt during the sessions.'
INDEX_ONLY=1

run_rest_api() {
  local AGENT_ROC_ITERATIONS=${AGENT_ROC_ITERATIONS:-8}
  local AGENT_GUIDE_STEPS=${AGENT_GUIDE_STEPS:-64}
  run_corpus_index rocsub
}
