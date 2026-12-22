source engines/shared/run.sh || return
CONFIG_NAME=bm25
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Inference: BM25 search (512-token chunks, overlap 64) retrieves the top 10 chunks.'

run_rest_api() {
  run_retrieval bm25 512
}
