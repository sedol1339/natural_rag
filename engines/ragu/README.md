# RAGU

GraphRAG engine with an HTTP server. Run datasets through `python -m natural_rag`.

Run all commands from the repository root.

## HTTP server

The server entry point is [`engines/ragu/serve.py`](serve.py).
`--index-params` and `--query-params` accept JSON objects with default
indexing and search settings. The server validates them at startup.
Request parameters (the client's `--params`) take precedence for each
top-level key. An existing index opens with the settings from its manifest.

Build the image and start the server with an empty index directory. The
HTTP API accepts the corpus in one request of up to 16 MiB. Set
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `EMBED_BASE_URL`,
`BUILDER_MODEL_NAME`, `ASSISTANT_MODEL_NAME`, `EMBEDDING_MODEL_NAME`,
and `EMBEDDING_DIM` in `.env.ragu`. The optional `DECISION_MODEL_NAME`
uses the same LLM endpoint and requires provider support for `logprobs`.
The endpoints must be reachable from the container.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag -t natural-rag-ragu engines/ragu
mkdir -p "$PWD/generated/ragu-http-index"
docker run --rm --env-file .env.ragu -p 127.0.0.1:8080:8080 \
  -v "$PWD/generated/ragu-http-index:/index" natural-rag-ragu
```

The server uses `graph-ragu` **0.1.0** from the
[`XieN-N/RAGU`](https://github.com/XieN-N/RAGU) fork. The exact revision is
pinned in [`pyproject.toml`](pyproject.toml). This revision includes the
decision model and differs from the upstream `RaguTeam/RAGU` tag `v0.1.0`.
If set, `LLM_CACHE` and `LLM_DEBUG_CACHE` must point outside the index directory.

```bash
curl -fsS http://127.0.0.1:8080/v1/health
```

`GET /v1/health` returns `empty` before the build and `ready` with a
persistent index ID after the build. Restarting with the same directory
preserves the ID. If an older CLI created the index without an HTTP
manifest, rebuild it with `natural_rag index` on a server with a new
empty index directory. The HTTP index files are stored under `storage/`.

```bash
client=(python -m natural_rag)
data=(--dataset-path tests/fixtures/demo)
answers=generated/ragu-http-run/demo/answers
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" \
  --params '{"query_engine":"decision","decision_options":{"select_hops":1}}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/ragu-http-run/demo/evals
```

| Operation | `--params` options |
|---|---|
| `POST /v1/index` | `simple_chunk_size` (2048), `simple_chunk_overlap` (0), and `use_llm_summarization` (`true`). Uses the simple chunker. |
| `POST /v1/answer` | `query_engine` (`local`, `query_plan`, `naive`, `decision`, `query_plan_decision`), `qa_top_k`, `context_budget`, `always_answer`, `reason_first`, `save_context`, and `debug`. Graph modes also support `use_chunks` and `use_summary`. |
| `POST /v1/answer` with a decision model | `decision_options` with `DecisionParams` fields such as `select_hops` and `select_threshold`, plus `decision_constraint`, `decision_prompt`, and `decision_stub`. Pass `"decision_stub":"cosine"` for a cosine similarity control. |

`POST /v1/index` accepts the optional top-level JSON string
`agent_description`. The `index` CLI reads it from `agent_description.txt`
in the dataset root. RAGU saves the description in the manifest and uses it
to prepare search queries and generate answers. In modes without a planner,
query preparation takes one additional LLM call. If the query changes,
RAGU stores it in `extra.search_query` in the answer file for replay.
To apply a description to an existing index, rebuild it in a new empty directory.

Indexing returns `index_seconds` and saves it in the manifest. By default,
the `extra` field in `answers/<i>.json` contains context, `context_tokens`,
`answer_seconds`, retrieval metrics, and `raw_answer` when `reason_first`
is enabled. With `debug=true`, fragments, metrics, and timing are also
stored in `extra.debug`, including when `save_context=false`. Replay also
requires recorded decision model probabilities. See the
[RAGU HTTP test](../../tests/integration/test_ragu_api.py) for an end-to-end example.

## Self-hosted OpenAI-compatible embedding model

Search an existing index with the same embedding model used to build it.
The [local RAGU config](configs/ragu%20local%2030k.sh) starts
`gte-multilingual-base` through the [model proxy](../../AGENTS.md#http-model-proxy-and-logs).

If the embedding service runs separately on port 8002, pass these settings
to the server.

```text
--embed-base-url http://127.0.0.1:8002/v1
--embedding-model-name gte-multilingual-base
--embedding-dim 768
```

## Decision model experiments

Start the server with `DECISION_MODEL_NAME=gpt-4o-mini` and index the dataset
as described above. The variants share one HTTP index and use separate
answer directories.

```bash
dataset=datasets/bl_tiny
api=(--url http://127.0.0.1:8080)
output=generated/ragu-http-run/bl_tiny
common=(--dataset-path "$dataset" "${api[@]}" --limit-questions 109)

python -m natural_rag infer "${common[@]}" \
  --answers-dir "$output/base/answers" \
  --params '{"query_engine":"local"}'

python -m natural_rag infer "${common[@]}" \
  --answers-dir "$output/dm_h2p30_na/answers" \
  --params '{"always_answer":true,"query_engine":"decision","decision_options":{"select_hops":2,"select_pool_chunks":30}}'

python -m natural_rag evaluate --dataset-path "$dataset" \
  --base-url https://api.openai.com/v1 \
  --answers-dir "$output/dm_h2p30_na/answers" \
  --out "$output/dm_h2p30_na/evals"
```

| Variant | Request parameters |
|---|---|
| `base` | `query_engine: local` |
| `base_na` | `base` with `always_answer: true` |
| `base800` | `base` with `context_budget: 800` |
| `dm` | `query_engine: decision` |
| `dm_h2p30` | `dm` with `select_hops: 2` and `select_pool_chunks: 30` in `decision_options` |
| `dm_h2p30_na` | `dm_h2p30` with `always_answer: true` |
| `aug_h2` | `dm_h2p30` with `select_keep_seed_context: true` in `decision_options` |
| `*_r` | The same variant with `reason_first: true` |

Running `infer` again clears the answer directory and generates fresh answers.

The `cosine` (`--selector cosine`) and `ppr_dm`/`ppr_nodm`
(`--ppr-chunks 5`) variants use older `LocalSearchEngine` flags. To
reproduce them, use commit `14bbcd8` of this repository and `7662b7e`
of the RAGU fork.

[Calibrating the decision model with Brier loss](extensions/README.md).

## BL runs

[Visualizing the saved graph](analysis/README.md).

`runs/all_experiments.sh 'ragu local 30k' 'Qwen 3.6 35B'` loads
[`ragu local 30k`](configs/ragu%20local%2030k.sh). `Qwen3.6-35B-A3B` builds
the graph and answers questions. The `local` mode searches the graph
directly. The embedding model is `gte-multilingual-base`. Both models
run through vLLM. MTP is enabled for the LLM.

### Other configurations from previous runs

These variants have no dedicated scripts in `configs/` yet. The
`query_plan` mode plans subqueries and passes them to graph search.

| Configuration | Search mode | Graph and answer LLM | Embedding model | Source |
|---|---|---|---|---|
| `gigachat_query_plan` | `query_plan` | `gigachat-3.1-lightning` at `http://127.0.0.1:8000/v1` | `gte-multilingual-base` at `http://127.0.0.1:8002/v1` | Slurm command for `bl_tiny` in `cascade/README.md` at revision `4f45f65` |
| `local` | `local` | `qwen/qwen3-vl-8b-instruct` via `https://api.vsellm.ru/v1` | `/data` at `http://127.0.0.1:8080/v1` | Smoke test on `bl_tiny` from `runs/test_all.py` on `main` |
| `query_plan` | `query_plan` | `qwen/qwen3-vl-8b-instruct` via `https://api.vsellm.ru/v1` | `/data` at `http://127.0.0.1:8080/v1` | Inference on an existing index from `README.md` on `main` |

Both Qwen variants used the index at
`generated/ragu-experiments/<dataset>/qwen/index` with adjacent
`local/answers` and `query_plan/answers` directories. The embedding model
name in requests was `/data`, and the original commands did not specify a
checkpoint. For a new run, put the embedding service on another port
since 8080 is used by the engine server.

All three variants used a chunk size of 2048 characters, zero overlap, and
LLM summarization. Embedding dimension was 768, and batch size was 32.
Search used `qa_top_k=20`, `use_chunks=true`, and `use_summary=false`.

## Answer format

`always_answer: true` disables abstention. With `reason_first: true`,
`answer` in `answers/<i>.json` stores the final Answer, and
`extra.raw_answer` stores the full text including Thought.

## Answer evaluation

For BL and other datasets, use the shared
[`python -m natural_rag evaluate`](../../AGENTS.md#answer-evaluation) command.
