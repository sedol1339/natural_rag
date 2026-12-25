# Diagnosing a saved Wikontic index

## Visualizing the experiment graph

`render_graph.py` reads triplets from the namespace in
`index/manifest.json` and renders an SVG using the Graphviz force-directed
layout (`sfdp`). Node size depends on the number of neighbors. The most
connected nodes have visible labels. Hover to see any entity name or
relationship type. Parallel relationships between a pair of nodes are
merged into one arrow that lists the relationship types. Use `--labels`
to control the number of labels. The SVG uses the same styling as RAGU
and FastGraphRAG.

For a running database, set `--qdrant-url` or `WIKONTIC_QDRANT_URL`.
For a saved database, stop the container so only one process opens the
storage, and use the same Qdrant binary version that created the index.

```bash
python engines/wikontic/analysis/render_graph.py \
  --index-dir generated/bl_medium/Qwen3.6_35B_preset/wikontic/index \
  --qdrant-bin /path/to/qdrant
```

By default, the result is saved as `graph.svg` next to `index/`.

## Index checks

Prepare a bundle with a manifest and Qdrant storage. Run the commands
from the repository root in Bash on Ubuntu. Repeat these checks for each
bundle before making the first paid request.

## Preparation

Install the diagnostic dependencies in a separate environment. Use the same
Contriever revision as at indexing time, since a different version can
silently change retrieval. The example assumes a copy of the weights at
`models/contriever`.

```bash
python -m pip install -e . -r engines/wikontic/analysis/requirements.txt tiktoken
export HF_MODEL_PATH="$PWD/models/contriever"
export WIKONTIC_DEVICE=cuda  # or cpu
export QDRANT_BIN="$PWD/qdrant"
curl -fLO https://github.com/qdrant/qdrant/releases/download/v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz
tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz
chmod +x "$QDRANT_BIN"
"$QDRANT_BIN" --version
```

The scripts start and stop Qdrant themselves. Use only one process per
storage directory. If the bundle is archived, extract it to a separate
directory.

```bash
bundle="${BUNDLE_DIR:?Set the path to the extracted bundle}"
analysis_dir=engines/wikontic/analysis
```

## 1. Validate the graph

```bash
python "$analysis_dir/validate_index.py" --bundle "$bundle"
```

Stop if the command exits with a nonzero status. Check `manifest.json`,
the `qdrant_storage/<RUN_ID>/` directory, the `validate_qdrant.log` file,
and lookup coverage. The graph can still be missing some `entity_aliases`
with `failures=0`.

If aliases are missing, estimate the scope of the recovery on a copy
of the bundle.

```bash
python engines/wikontic/extensions/backfill_entity_aliases.py --bundle "$bundle" --dry-run
```

Omitting `--dry-run` modifies the index. The script adds entity names from
triplets as their own aliases. Lost spelling variants remain unrecoverable
with this method. Record the recovery in the report and rerun validation.

## 2. Choose a hop depth

```bash
python "$analysis_dir/measure_hop_depth.py" --bundle "$bundle"
```

The default mode includes every reached triplet in the prompt. A greater
depth on a shared graph can exhaust the model's context window. Check the
`HUB` column and p90 at different seed set sizes. In one run at depth 2,
for example, a single node named `cancer` yielded 116,007 tokens.

The script reserves 16,384 of 128,000 tokens for the answer. Check the
budget against your model. If every depth fails the check, the script
still suggests depth 1. Stop if the first hop already exceeds the budget.

## Running the dataset

Start the [Wikontic HTTP server](../README.md) with the HTTP manifest and
matching Qdrant storage. For an older bundle without an HTTP manifest,
build the index from the original dataset using `natural_rag index`.
Check that `GET /v1/health` returns `ready` and pass the measured hop
depth in the JSON request parameters.

```bash
python -m natural_rag infer --url http://127.0.0.1:8080 \
  --dataset-path "${DATASET_PATH:?Set the path to the source dataset}" \
  --answers-dir "${ANSWERS_DIR:?Set the answers directory}" \
  --params "{\"hop_depth\":${HOP_DEPTH:?Set the validated hop depth},\"debug\":true}"
```

For evaluation, run `natural_rag evaluate` with the same dataset and
answers directory. Set a new `--answers-dir` when changing the depth.
