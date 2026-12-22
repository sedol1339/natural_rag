source engines/shared/run.sh || return
CONFIG_NAME=bm25_rerank
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Inference: BM25 search (512-token chunks, overlap 64) retrieves the top 30 chunks. The reranker selects the top 10.'
USE_INDEX=(bm25:/index)

run_rest_api() {
  run_retrieval bm25 512 --rerank-model Qwen3-Reranker-0.6B
}
