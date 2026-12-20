source engines/shared/run.sh || return
CONFIG_NAME=plain
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index plain
}
