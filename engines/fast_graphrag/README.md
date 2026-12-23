# FastGraphRAG

## HTTP server

From the repository root, build the image and start the server with an empty
index directory. Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`,
`EMBED_MODEL`, and `EMBEDDING_DIM` in
`$HOME/.config/natural-rag/fast-graphrag.env`. Set `EMBED_BASE_URL` if you
use a separate embedding provider. The provider endpoints must be reachable
from the container.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag -t natural-rag-fast-graphrag engines/fast_graphrag
run=generated/fast-http-01
index="$PWD/$run/bl_tiny/index"
mkdir -p "$index"
docker run --rm --name natural-rag-fast-graphrag \
  --env-file "$HOME/.config/natural-rag/fast-graphrag.env" \
  -p 127.0.0.1:8081:8080 -v "$index:/index" natural-rag-fast-graphrag
```

In another terminal, activate the client environment and run these commands
from the repository root.

```bash
client=(python -m natural_rag)
data=(--dataset-path datasets/bl_tiny)
answers=generated/fast-http-01/bl_tiny/answers
api=(--url http://127.0.0.1:8081)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers"
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/fast-http-01/bl_tiny/evals
```

- `GET /v1/health` returns `empty` or `ready`. In the `ready` state, the
  server returns the index ID, FastGraphRAG version, and corpus fingerprint.
- `POST /v1/index` accepts the corpus in a single request of up to 16 MiB,
  with `params: {}` and an optional `agent_description`. The engine saves
  the description in the manifest and adds it to the system prompts for
  extracting entities from the question and generating the answer.
- `POST /v1/answer` accepts the index ID, a question, and optional
  `params.debug`. With `true`, the response includes retrieved fragments with
  chunk IDs and scores, plus the time taken to answer. The client writes these
  details to the `extra` field in `answers/<i>.json`.

To reuse the index, start the server with the same volume, versions, and model
settings. Run `infer` and skip `index`. To rebuild, run
`python -m natural_rag index`. The server clears the directory before building.
The server adapter is in [`engines/fast_graphrag/serve.py`](serve.py).
Mount trusted indexes only, since FastGraphRAG loads pickle files.

The end-to-end test checks the built image on Linux with the shared client
and a local provider that returns fixed responses.

```bash
NATURAL_RAG_FAST_GRAPHRAG_IMAGE=natural-rag-fast-graphrag \
  python -m unittest discover -s tests/integration -p test_fast_graphrag_api.py
```
