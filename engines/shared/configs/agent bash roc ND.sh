source engines/shared/run.sh || return
CONFIG_NAME='agent bash roc ND'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: The heavy indexing model generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.
Inference:
- Corpus agent with Bash (tool_choice=auto, max 4,096 tokens per step).
- The context includes llms.txt. Summaries are available via Bash in /corpus/roc. The prompt omits agent_description.txt.'
USE_INDEX=(plain:/index roc:/roc)
AGENT_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_agent_api tools --max-completion-tokens 4096 --guide-dir /roc --roc --no-description
}
