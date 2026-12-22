source engines/shared/run.sh || return
CONFIG_NAME=plain
CONFIG_DESCRIPTION='The index stores corpus documents as text files alongside a source catalog. Building the index requires no model calls.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index plain
}
