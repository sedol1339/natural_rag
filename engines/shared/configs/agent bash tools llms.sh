source engines/shared/run.sh || return
CONFIG_NAME='agent bash tools llms'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: A single Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto).
- The context includes llms.txt.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_agent_api tools --require-first-tool --guide-dir /llms
}
