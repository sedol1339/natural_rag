source engines/shared/run.sh || return
CONFIG_NAME=dense_512_bm25_rerank_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Indexing: A single Kimi K3 Bash session generates llms.txt.
Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results. The context includes llms.txt.'
USE_INDEX=(dense_512:/index bm25:/bm25 llms:/llms)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --guide-dir /llms --rerank-model Qwen3-Reranker-0.6B
}
