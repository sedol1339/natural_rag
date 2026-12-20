source engines/shared/run.sh || return
CONFIG_NAME=dense_512

run_rest_api() {
  run_retrieval dense 512
}
