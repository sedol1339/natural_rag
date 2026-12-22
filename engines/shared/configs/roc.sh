source engines/shared/run.sh || return
CONFIG_NAME=roc
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Indexing: Kimi K3 generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index roc
}
