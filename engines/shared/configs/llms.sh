source engines/shared/run.sh || return
CONFIG_NAME=llms
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index llms
}
