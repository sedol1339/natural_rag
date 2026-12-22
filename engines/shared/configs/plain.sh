source engines/shared/run.sh || return
CONFIG_NAME=plain
CONFIG_DESCRIPTION='Indexing: Save the corpus as text files with a source catalog.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index plain
}
