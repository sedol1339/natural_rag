source "${BASH_SOURCE[0]%/*}/dense_gigachat_512.sh" || return
CONFIG_NAME=dense_gigachat_1024

run_rest_api() {
  run_dense_gigachat 1024
}
