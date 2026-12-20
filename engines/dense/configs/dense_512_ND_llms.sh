source "${BASH_SOURCE[0]%/*}/dense_512_ND.sh" || return
CONFIG_NAME=dense_512_ND_llms

run_rest_api() {
  run_dense 512 "" --guide
}
