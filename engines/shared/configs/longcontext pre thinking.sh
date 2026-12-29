source engines/shared/run.sh || return
CONFIG_NAME='longcontext pre thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Thinking enabled. llms.txt, question, full corpus sorted by title, agent description, repeated question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api pre thinking --guide-dir /llms
}
