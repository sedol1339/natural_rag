source engines/shared/run.sh || return
CONFIG_NAME=agent_dense_bash_tools
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Inference:
- Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto).
- Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks.'
USE_INDEX=(plain:/index dense_512:/dense)

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10
}
