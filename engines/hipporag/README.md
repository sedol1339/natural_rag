# HippoRAG

## HTTP server

The server uses Python 3.12 and CPU-only PyTorch on Linux x86-64.
Generation and embedding use OpenAI-compatible APIs. Set `OPENAI_API_KEY`
in `$HOME/.config/natural-rag/hipporag.env` and, if needed, set
`OPENAI_BASE_URL`, `EMBED_BASE_URL`, `LLM_MODEL`, and `EMBED_MODEL`.
Both APIs use the same key. The embedding model name must contain
`text-embedding`, as required by HippoRAG. The default models are
`gpt-4o-mini` and `text-embedding-3-small`. Set the retrieval depth and
the number of documents used to answer with the server flags
`--retrieval-top-k` and `--qa-top-k`.
The `hipporag` config enables `--vllm-embedding-truncation`, so vLLM
truncates long embedding inputs from the right to the model's context limit.
Fact extraction uses the full documents. `--qa-prompt-tokens 24000` caps
the QA prompt based on an approximate `o200k_base` token count, including
the question and template. Documents are included in relevance order, and
the last document may be truncated. If the context overflows, the budget
is halved. The index and the documents in `extra.fragments` are kept in full.
The internal SQLite LLM cache is disabled so that every request goes
through the shared model proxy and is logged, including cache hits in the proxy.

Run these commands from the repository root.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag -t natural-rag-hipporag engines/hipporag
run=generated/hippo-http-01
index="$PWD/$run/bl_tiny/index"
mkdir -p "$index"
docker run --rm --name natural-rag-hipporag \
  --env-file "$HOME/.config/natural-rag/hipporag.env" \
  -p 127.0.0.1:8082:8080 -v "$index:/index" natural-rag-hipporag
```

In another terminal, use the shared client environment.

```bash
client=(python -m natural_rag)
data=(--dataset-path datasets/bl_tiny)
answers=generated/hippo-http-01/bl_tiny/answers
api=(--url http://127.0.0.1:8082)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers"
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/hippo-http-01/bl_tiny/evals
```

For `POST /v1/index`, send `params: {}` and, optionally,
`agent_description`. The engine saves the description in the manifest and
adds it to the system prompts for filtering facts and generating the answer.
`POST /v1/answer` accepts optional `params.debug`. With `true`, the response
includes the retrieved documents, their scores, and generation time. The
client saves these in the `extra` field in `answers/<i>.json`.
The server accepts the corpus in one request of up to 16 MiB.
`GET /v1/health` returns the ID after checking the graph, embeddings, and OpenIE
data. After restarting with the same volume and settings, run `infer` on
the existing index. To rebuild, run `python -m natural_rag index`. The server
clears the directory before building. The server adapter is in
[`engines/hipporag/serve.py`](serve.py). Mount trusted indexes only, since
HippoRAG loads the graph from pickle.

The end-to-end test checks the built image with the shared client and a
mock OpenAI provider.

```bash
NATURAL_RAG_HIPPORAG_IMAGE=natural-rag-hipporag \
  python -m unittest discover -s tests/integration -p test_hipporag_api.py
```
