source "${BASH_SOURCE[0]%/*}/dense_512.sh" || return
CONFIG_NAME=dense_480

run_rest_api() {
  run_dense 480
}
