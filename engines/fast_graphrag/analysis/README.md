# Diagnosing a saved FastGraphRAG index

## Visualizing the experiment graph

`render_graph.py` reads `index/storage/graph_igraph_data.pklz` and renders
an SVG using the Graphviz force-directed layout (`sfdp`). Node size depends
on the number of neighbors. The most connected nodes have visible labels.
Hover to see any entity name or relationship description. Parallel
relationships between a pair of nodes are merged into one edge. The
FastGraphRAG graph is undirected. Use `--labels` to control the number of labels.

The script requires Graphviz and igraph at version 0.11.9, pinned in the
FastGraphRAG lockfile. Use a trusted index because the graph is stored in
pickle. Run the following commands from the repository root. uv prepares the
environment with igraph for the script.

```bash
sudo apt-get install graphviz
uv run --no-project --with igraph==0.11.9 python engines/fast_graphrag/analysis/render_graph.py \
  --index-dir generated/bl_medium/Qwen3.6_35B_preset/fast_graphrag/index
```

By default, the script saves the result as `graph.svg` next to `index/`.
Use `--output` to choose another path.
