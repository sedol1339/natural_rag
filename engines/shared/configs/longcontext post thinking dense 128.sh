source engines/shared/run.sh || return
CONFIG_NAME='longcontext post thinking dense 128'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Inference: Thinking enabled. llms.txt, full corpus sorted by title, agent description, top four 128-token dense passages, question.'
USE_INDEX=(plain:/index llms:/llms 'dense 128:/dense')

run_rest_api() {
  local LLM_GPU_MEMORY_UTILIZATION=${LLM_GPU_MEMORY_UTILIZATION:-0.85}
  run_longcontext_api post thinking --dense-dir /dense --dense-top-k 4 --chunk-size 128
}
