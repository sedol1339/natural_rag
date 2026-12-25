# LightRAG

## HTTP server in Docker

From the repository root, build the image and run the example with a new
index. Run the client in the root project's environment.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag \
  --build-context retrieval=./engines/shared/components/retrieval \
  -t natural-rag-lightrag engines/lightrag
DATASET_PATH=datasets/bl_tiny INDEX_DIR=generated/light-01/bl_tiny/index \
  ANSWERS_DIR=generated/light-01/bl_tiny/answers bash examples/lightrag.sh
```

Before running the example, fill in `.env.lightrag`. The server needs
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`, `EMBED_MODEL`, and
`EMBEDDING_DIM` for your OpenAI-compatible provider. Set `EMBED_BASE_URL`
if the embedding provider has a separate endpoint. All endpoints must
be reachable from the container. `LLM_CACHE=false` disables the response
cache, and `MAX_PARALLEL_INSERT` sets indexing concurrency.

The example publishes port 8080 on localhost, mounts
`generated/light-01/bl_tiny/index` at `/index`, builds the index, and
writes answers. Use the shared LLM judge for evaluation. Set the paths
with `DATASET_PATH`, `INDEX_DIR`, and `ANSWERS_DIR`. The variables
`LIGHTRAG_PORT`, `LIGHTRAG_ENV_FILE`, and `LIGHTRAG_QUERY_PARAMS` override
the example's defaults.

- `GET /v1/health` reports `empty` or `ready`. After a successful build,
  the `ready` response includes a persistent index ID, the engine version,
  and the corpus fingerprint.
- `POST /v1/index` accepts `params: {}`, the corpus, and an optional
  `agent_description` in one JSON request of up to 16 MiB. The engine saves
  the description in the manifest and adds it to the system prompt for
  generating the answer.
- `POST /v1/answer` accepts `params: {"query_mode":"hybrid","debug":false}`.
  The available modes are `naive`, `local`, `global`, `hybrid`, and `mix`.
  Empty `params` use `QUERY_MODE`, which defaults to `naive`. With
  `debug=true`, the response includes available retrieval context and
  generation time. The shared client stores the object in `extra` in
  `answers/<i>.json`.

To reuse the index, start the container with the same volume, model settings,
`QUERY_MODE`, and `LLM_CACHE`. Run `python -m natural_rag infer` with
the server URL, the same dataset, and the desired `--params`. Use a new
`--answers-dir` for a new set of parameters. To rebuild, run
`python -m natural_rag index`. The server clears the directory before
building. The server adapter is in [`engines/lightrag/serve.py`](serve.py).

The end-to-end HTTP test checks the built image on Linux with fixed model
responses. Run it from the repository root.

```bash
NATURAL_RAG_LIGHTRAG_IMAGE=natural-rag-lightrag \
  python -m unittest discover -s tests/integration -p test_lightrag_api.py
```

## Alternative retrieval modes

The `lightrag_local`, `lightrag_global`, and `lightrag_mix` configs use an
existing `lightrag_hybrid` index for the same dataset with different query
modes. They disable the internal LLM cache so the index can be opened
read-only.

```bash
runs/all_experiments.sh lightrag_local Qwen3.6_35B_preset bl_medium
runs/all_experiments.sh lightrag_global Qwen3.6_35B_preset bl_medium
runs/all_experiments.sh lightrag_mix Qwen3.6_35B_preset bl_medium
```

The `lightrag_mix_rerank` config also enables Qwen3-Reranker-0.6B via
`--native-rerank-model`. LightRAG ranks the combined text chunks from graph
and vector retrieval before assembling the answer context.

```bash
runs/all_experiments.sh lightrag_mix_rerank Qwen3.6_35B_preset bl_medium
```

## Inference with llms.txt

The `lightrag_hybrid_llms` config uses existing `lightrag_hybrid` and `llms`
indexes for the same dataset. `--guide-dir /llms` appends the contents of
`llms.txt` to the corpus description in the answer generation prompt. The
internal LLM cache is disabled so the index can be opened read-only.

```bash
runs/all_experiments.sh lightrag_hybrid_llms Qwen3.6_35B_preset bl_medium
```

## Inference with combined retrieval

The `lightrag_hybrid_comb` config uses four existing indexes for the same
dataset (`plain`, `dense_512`, `bm25`, and `lightrag_hybrid`). Dense and
BM25 search with RRF run on the original question, and Qwen3-Reranker-0.6B
ranks up to 30 candidates. The top 10 passages, with paths from the plain
index, are added to `QueryParam.user_prompt` alongside the corpus description.
LightRAG performs its own search in hybrid mode and generates an answer.
The response stores the passages in `extra.context`.

```bash
runs/all_experiments.sh lightrag_hybrid_comb Qwen3.6_35B_preset bl_medium
```

## Indexing with ROC

The `lightrag_hybrid_roc` config uses existing `llms` and `roc` indexes
for the same dataset. On `POST /v1/index`, `--roc-dir /roc` adds all
summaries from the ROC directory to the request documents. The new index
stores `llms.txt` from `/llms` and uses it when generating answers. Once built,
the index contains everything needed for inference.

```bash
runs/all_experiments.sh lightrag_hybrid_roc Qwen3.6_35B_preset bl_medium
```

## Checking a relocated index

```bash
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/bl_tiny/Qwen3.6_35B_preset/lightrag_hybrid/index \
  --make-dirs

# The full probe requires running embedding and LLM endpoints
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/bl_tiny/Qwen3.6_35B_preset/lightrag_hybrid/index \
  --probe
```

The offline check looks for `graph_chunk_entity_relation.graphml`,
`vdb_entities.json`, `vdb_relationships.json`, and `vdb_chunks.json`.

## Visualizing the experiment graph

`analysis/render_graph.py` reads `index/graph_chunk_entity_relation.graphml`
and renders an SVG using the Graphviz force-directed layout (`sfdp`). Node
size depends on the number of neighbors, and the most connected nodes
have visible labels. Hover to see any entity name or relationship keyword.

The script requires NetworkX, included in the LightRAG environment,
and Graphviz.

```bash
sudo apt-get install graphviz
engines/lightrag/.venv/bin/python engines/lightrag/analysis/render_graph.py \
  --index-dir generated/bl_medium/Qwen3.6_35B_preset/lightrag_hybrid/index
```

The result is saved as `graph.svg` next to `index/`. Use `--output` to
choose a different path and `--labels` to control the number of labels
(defaults to 30).
