source engines/shared/run.sh || return
CONFIG_NAME='agent bash llms ND'
USE_INDEXING_LLM=0
USE_INDEXING_HEAVY_LLM=1
USE_INFERENCE_LLM=1
USE_EMBEDDER=0
USE_RERANKER=0
CONFIG_DESCRIPTION='Indexing: A single Bash session generates llms.txt.
Inference:
- Corpus agent with Bash (tool_choice=auto, max 4,096 tokens per step).
- The context includes llms.txt. The prompt omits agent_description.txt.'
USE_INDEX=(plain:/index llms:/llms)
AGENT_DATASET_ARGS=(--no-agent-description)

run_rest_api() {
  run_agent_api tools --max-completion-tokens 4096 --guide-dir /llms --no-description
}
