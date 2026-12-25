source engines/shared/run.sh || return
CONFIG_NAME='agent dense bash thinking llms'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: A single Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (thinking on, tool_choice=auto).
- Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks.
- The context includes llms.txt.'
USE_INDEX=(plain:/index 'dense 512:/dense' llms:/llms)

run_rest_api() {
  run_agent_api thinking --dense-top-k 10 --guide-dir /llms
}
