source engines/shared/run.sh || return
CONFIG_NAME=agent_dense_bash_tools
CONFIG_DESCRIPTION='A Qwen3.6-35B-A3B agent with thinking disabled uses Bash to explore the corpus. The first step requires a tool call (tool_choice=required).
Dense retrieval adds the 10 chunks most similar to the question to the context, using cosine similarity between gte-multilingual-base embeddings (512-token chunks, 64-token overlap).'
USE_INDEX=(plain:/index dense_512:/dense)

run_rest_api() {
  run_agent_api tools --require-first-tool --dense-top-k 10
}
