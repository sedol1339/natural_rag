source engines/shared/run.sh || return
CONFIG_NAME=dense_1024

run_rest_api() {
  run_retrieval dense 1024
}
