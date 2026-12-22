source engines/shared/run.sh || return
CONFIG_NAME=rocsub
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Indexing: 20 sessions with Bash and BM25, at least 20 delegated searches per session. Kimi writes searchable documents and llms.txt during the sessions.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index rocsub
}
