source engines/shared/run.sh || return
CONFIG_NAME=bm25
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
BM25 adds the top 10 chunks to the context by matching terms from the question against titles and chunk text (SQLite FTS5, 512-token chunks, 64-token overlap).'

run_rest_api() {
  run_retrieval bm25 512
}
