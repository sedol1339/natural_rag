# Diagnosing a saved HippoRAG index

## Visualizing the experiment graph

`render_graph.py` reads `graph.pickle` from `index/storage/` and renders an
SVG using the Graphviz force-directed layout (`sfdp`). Node size depends on
the number of neighbors. Use `--labels` to control the number of labels.
The graph contains entities and document nodes labeled with the `[chunk]`
prefix and the title or opening text. Hover to see node labels and edge
weights. Parallel edges are merged and their weights are listed in the
tooltip. The HippoRAG graph is undirected. The SVG uses the same styling as
RAGU and FastGraphRAG.

The script requires igraph and Graphviz. Use a trusted index because the
graph is stored in pickle. Run the commands from the repository root.

```bash
sudo apt-get install graphviz
uv run --no-project --with igraph==0.11.9 python engines/hipporag/analysis/render_graph.py \
  --index-dir generated/bl_medium/Qwen3.6_35B_preset/hipporag/index
```

By default, the script saves the result as `graph.svg` next to `index/`.
Use `--output` to choose another path.
