source engines/shared/run.sh || return
CONFIG_NAME=bm25

run_rest_api() {
  run_retrieval bm25 512
}
