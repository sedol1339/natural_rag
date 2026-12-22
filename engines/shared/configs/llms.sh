source engines/shared/run.sh || return
CONFIG_NAME=llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Indexing: A single Kimi K3 Bash session generates llms.txt (max 9,000 characters).'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index llms
}
