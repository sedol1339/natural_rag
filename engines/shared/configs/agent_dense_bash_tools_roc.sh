source engines/shared/run.sh || return
CONFIG_NAME=agent_dense_bash_tools_roc
CONFIG_DESCRIPTION='Model (indexing): Kimi K3
Model (inference): Qwen3.6-35B-A3B
Model (embeddings): gte-multilingual-base
Indexing: Kimi K3 generates llms.txt in one Bash session, then writes corpus summaries over 20 sequential Bash sessions.
Inference:
- Corpus agent with Bash (thinking off, tool_choice=required on step 1, then auto).
- Vector search (512-token chunks, overlap 64) retrieves the top 10 chunks.
- The context includes llms.txt. Summaries are available via Bash in /corpus/roc.'
USE_INDEX=(plain:/index dense_512:/dense roc:/roc)

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10 --guide-dir /roc --roc
}
