source engines/shared/run.sh || return
CONFIG_NAME=dense_512_bm25_rerank_llms
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
Dense retrieval (gte-multilingual-base, cosine similarity) and BM25 each retrieve 30 chunks (512-token chunks, 64-token overlap). Reciprocal rank fusion (RRF, k=60) combines the rankings. Qwen3-Reranker-0.6B reranks the top 30 candidates and selects 10 for the context.
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.'
USE_INDEX=(dense_512:/index bm25:/bm25 llms:/llms)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /bm25 --guide-dir /llms --rerank-model Qwen3-Reranker-0.6B
}
