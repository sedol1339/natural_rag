source engines/shared/run.sh || return
CONFIG_NAME='longcontext post thinking'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Thinking enabled. llms.txt, full corpus sorted by title, agent description, question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api post thinking --guide-dir /llms
}
