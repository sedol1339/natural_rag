# Graph agent

The `graph_agent_lightrag` config uses an existing `lightrag_hybrid` index
for the dataset. The `graph_agent_lightrag_llms` config also mounts the
`llms` index through `--guide-dir` and passes `llms.txt` to the agent
before the question. Both configs use LightRAG tools to find nodes and
edges, read nodes, and retrieve source chunks. `graph_read_node` returns the
full node description and pairs of neighbor names and the first sentence
of each relationship description. A string passed as `entity_names` is
treated as a one-item list. `graph_read_edge` returns the full description
of the relationship between two nodes. When reading nodes, edges, or source
chunks, the engine retries without the surrounding quotation marks if it
finds no exact match for the entity name.

Use `--tools` at server startup to select the tools available to the agent
as a comma-separated list. All tools are available by default.
`graph_text_search` searches the graph and chunks for literal matches and is
disabled in both configs.

Select the system prompt with `--prompt-preset` (defaults to `default`).
Both configs select the `lightrag` preset, which asks the agent to start
with `graph_local` and `graph_global` using keywords from the question and
request 40 results from each. The first turn requires a tool call. On later
turns the model can continue searching or answer.

Once the required indexes are ready, run these commands from the repository root.

```bash
bash runs/runner/build.sh graph_agent
bash runs/all_experiments.sh graph_agent_lightrag Qwen3.6_35B_preset bl_medium
bash runs/all_experiments.sh graph_agent_lightrag_llms Qwen3.6_35B_preset bl_medium
```
