# Diagnosing a saved RAGU index

## Visualizing the experiment graph

`render_graph.py` reads `index/storage/knowledge_graph.gml` and renders an
SVG using the Graphviz force-directed layout (`sfdp`). Node size depends on
the number of neighbors. The most connected nodes have visible labels.
Hover to see any entity name or relationship type. Parallel relationships
between a pair of nodes are merged into one arrow that lists the
relationship types. Use `--labels` to control the number of labels.

The script requires NetworkX, included in the RAGU environment, and
Graphviz. Run the commands from the repository root.

```bash
sudo apt-get install graphviz
engines/ragu/.venv/bin/python engines/ragu/analysis/render_graph.py \
  --index-dir generated/bl_medium/Qwen3.6_35B_preset/ragu_local_30k/index
```

By default, the script saves the result as `graph.svg` next to `index/`.
Use `--output` to choose another path.
