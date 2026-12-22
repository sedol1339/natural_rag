source engines/shared/run.sh || return
CONFIG_NAME=dense_512_bm25_rocsub_rerank_llms
CONFIG_DESCRIPTION='Model (indexing): Kimi K3 with local Qwen3.6-35B-A3B subagents
Model (inference): Qwen3.6-35B-A3B
Model (rerank): Qwen3-Reranker-0.6B
Model (embeddings): gte-multilingual-base
Indexing: Reuse the combined BM25 and vector indexes over originals and ROCsub summaries.
Inference: BM25 and vector search (512-token chunks, overlap 64) each retrieve 30 chunks. RRF (k=60) merges the rankings. The reranker selects the top 10 from the first 30 results. The context includes llms.txt from the standalone llms configuration.'
USE_INDEX=(agent_comb_rocsub_bash_thinking_bm25:/index llms:/llms)

run_rest_api() {
  run_retrieval dense 512 --bm25-dir /index/index --guide-dir /llms --rerank-model Qwen3-Reranker-0.6B
}
