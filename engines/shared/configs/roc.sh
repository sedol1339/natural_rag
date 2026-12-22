source engines/shared/run.sh || return
CONFIG_NAME=roc
CONFIG_DESCRIPTION='Kimi K3 writes its own llms.txt guide in one Bash session, then spends 20 consecutive Bash sessions comparing sources and writing topic summaries.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index roc
}
