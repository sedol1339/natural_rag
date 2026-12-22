source engines/shared/run.sh || return
CONFIG_NAME=dense_1024
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
Dense retrieval adds the 10 chunks most similar to the question to the context, using cosine similarity between gte-multilingual-base embeddings (1024-token chunks, 64-token overlap).'

run_rest_api() {
  run_retrieval dense 1024
}
