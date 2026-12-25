# NanoGraphRAG

## HTTP server

In the env file, set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`,
`EMBED_MODEL`, and `EMBEDDING_DIM`. Set `EMBED_BASE_URL` for a separate
embedding endpoint. The provider endpoints must be reachable from the container.
The `nano_graphrag` config enables `--vllm-embedding-truncation`, so vLLM
truncates long embedding inputs from the right to the model's context limit.
Start the server with an empty index directory from the repository root.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag \
  --build-context retrieval=./engines/shared/components/retrieval -t natural-rag-nano-graphrag engines/nano_graphrag
run=generated/nano-http-01
index="$PWD/$run/bl_tiny/index"
mkdir -p "$index"
docker run --rm --name natural-rag-nano-graphrag \
  --env-file "$HOME/.config/natural-rag/nano-graphrag.env" \
  -p 127.0.0.1:8083:8080 -v "$index:/index" natural-rag-nano-graphrag
```

In another terminal, run the shared client.

```bash
client=(python -m natural_rag)
data=(--dataset-path datasets/bl_tiny)
answers=generated/nano-http-01/bl_tiny/answers
api=(--url http://127.0.0.1:8083)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params '{"query_mode":"local"}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/nano-http-01/bl_tiny/evals
```

- `GET /v1/health` returns `empty` or `ready`. In the `ready` state,
  the response includes the index ID, engine version, and corpus fingerprint.
- `POST /v1/index` accepts a single request of up to 16 MiB with
  `params: {}` and optional `agent_description`. The engine saves the
  description in the manifest and adds it to the system prompts when answering.
- `POST /v1/answer` accepts the index ID, a question, and optional
  `query_mode` (`local` by default, `naive`, or `global`) and `debug`.
  All three modes use the same server-side index. `--query-mode` sets
  the server default and the request parameter takes precedence. With
  `debug=true`, the server returns the available retrieval context and
  timing. The client saves those details in `extra` in `answers/<i>.json`.

To reuse the index, start the server with the same volume, engine version,
and model settings, then run `infer`. To rebuild, run
`python -m natural_rag index`. The server clears the directory before
building. The server adapter is in [`engines/nano_graphrag/serve.py`](serve.py).

The image build downloads the `o200k_base` vocabulary.

The end-to-end test checks the built image with the shared client and a
local OpenAI-compatible provider that returns fixed responses.

```bash
NATURAL_RAG_NANO_GRAPHRAG_IMAGE=natural-rag-nano-graphrag \
  python -m unittest discover -s tests/integration -p test_nano_graphrag_api.py
```

## Inference with combined retrieval

The `nano_graphrag_comb` config uses existing `plain`, `dense_512`,
`bm25`, and `nano_graphrag` indexes for the same dataset. Dense and BM25
search with RRF return up to 30 candidates, and Qwen3-Reranker-0.6B selects
10 passages. The passages are added to the LLM user prompt alongside the
original question. NanoGraphRAG searches in its default `local` mode or
the mode explicitly specified in `query_mode`. The response stores the
passages in `extra.context`.

```bash
runs/all_experiments.sh nano_graphrag_comb Qwen3.6_35B_preset bl_medium
```

## Visualizing the experiment graph

`analysis/render_graph.py` reads `index/storage/graph_chunk_entity_relation.graphml`
and renders an SVG using the Graphviz force-directed layout (`sfdp`). Node
size depends on the number of neighbors, and the most connected nodes have
visible labels. Hover to see any entity name or relationship description.
Edges are drawn without arrows because NanoGraphRAG stores an undirected graph.

The script requires NetworkX, included in the NanoGraphRAG environment,
and Graphviz.

```bash
sudo apt-get install graphviz
engines/nano_graphrag/.venv/bin/python engines/nano_graphrag/analysis/render_graph.py \
  --index-dir generated/bl_medium/Qwen3.6_35B_preset/nano_graphrag/index
```

The result is saved as `graph.svg` next to `index/`. Use `--output` to
choose a different path and `--labels` to control the number of labels
(defaults to 30).
