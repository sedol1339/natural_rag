source engines/shared/run.sh || return
CONFIG_NAME=dense_512_ND
USE_INDEX=(dense_512:/index)
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --no-description
}
