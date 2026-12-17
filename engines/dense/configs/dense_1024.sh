source "${BASH_SOURCE[0]%/*}/dense_512.sh" || return
CONFIG_NAME=dense_1024

run_rest_api() {
  run_dense 1024
}
