source engines/shared/run.sh || return
CONFIG_NAME=dense_512_ND_llms
CONFIG_DESCRIPTION='Qwen3.6-35B-A3B answers the question using passages retrieved from the corpus.
Dense retrieval adds the 10 chunks most similar to the question to the context, using cosine similarity between gte-multilingual-base embeddings (512-token chunks, 64-token overlap).
The context includes llms.txt, a corpus guide that Kimi K3 wrote in a single Bash session as an autonomous agent.
The answer prompt omits the dataset description from agent_description.txt.'
USE_INDEX=(dense_512:/index llms:/llms)
DENSE_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_retrieval dense 512 --guide-dir /llms --no-description
}
