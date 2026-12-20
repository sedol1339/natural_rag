source engines/shared/run.sh || return
CONFIG_NAME=dense_512_ND_llms
USE_INDEX=(dense_512:/index llms:/llms)
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --guide-dir /llms --no-description
}
