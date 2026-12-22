source engines/shared/run.sh || return
CONFIG_NAME=dense_512_rerank
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
Dense retrieval selects 30 chunks by cosine similarity between gte-multilingual-base embeddings (512-token chunks, 64-token overlap). Qwen3-Reranker-0.6B reranks them and selects the top 10 for the context.'
USE_INDEX=(dense_512:/index)

run_rest_api() {
  run_retrieval dense 512 --rerank-model Qwen3-Reranker-0.6B
}
