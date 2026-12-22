source engines/shared/run.sh || return
CONFIG_NAME=agent_dense_bash_tools_roc
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking disabled uses Bash to explore the corpus. The first step requires a tool call (tool_choice=required).
Dense retrieval adds the 10 chunks most similar to the question to the context, using cosine similarity between gte-multilingual-base embeddings (512-token chunks, 64-token overlap).
The context includes llms.txt. The agent can use Bash to read topic summaries in /corpus/roc and check them against the original documents. Kimi K3 wrote the guide in one Bash session and the summaries over the next 20 sessions.'
USE_INDEX=(plain:/index dense_512:/dense roc:/roc)

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10 --guide-dir /roc --roc
}
