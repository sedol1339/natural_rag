source engines/shared/run.sh || return
CONFIG_NAME='agent dense bash tools roc'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=1
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: The heavy indexing model generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.
Inference:
- Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto).
- Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks.
- The context includes llms.txt. Summaries are available via Bash in /corpus/roc.'
USE_INDEX=(plain:/index 'dense 512:/dense' roc:/roc)

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10 --guide-dir /roc --roc
}
