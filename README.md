# Natural RAG

- [`natural_rag/datasets/`](natural_rag/datasets/) — support for datasets with evaluation rubrics.
- [`datasets/`](datasets/) — documents, questions, and answer evaluation rubrics.
- [`engines/`](engines/) — RAG engines with a common REST API.
- [`natural_rag/`](natural_rag/) — CLI for running engines and evaluating answers, model proxy, and dashboard.
- [`examples/`](examples/) — example runs.
- [Shared indexes and combined retrieval](engines/shared/README.md)
- [`runs/all_experiments.sh`](runs/all_experiments.sh) — experiments with local models and Docker.
- [`tests/`](tests/) — project tests.

Natural RAG compares answer quality across RAG engines on datasets from a
[shared registry](natural_rag/datasets/benchmarks.py). The GraphRAG wrappers and
the [tree-based](engines/hierarchical/README.md), [dense](engines/shared/dense.md),
[lexical BM25](engines/shared/bm25.md), [agent-based](engines/shared/agent.md), and
[no-corpus](engines/nocorpus/README.md) baselines expose the same REST API for
indexing documents and answering questions. An LLM judge evaluates answers
against the dataset rubrics.

## Running an experiment

For the full pipeline, use the [experiment dashboard](runs/runner/README.md).
The runner copies the completed index from the A100 server to the VPS before
inference. If inference stops, click **Resume** to reuse the saved index. Once
the runner copies the answers, it releases the A100 and queues Luna evaluation
separately on the VPS.

To run indexing and inference manually, activate `.venv`, configure the model
proxy, and build the engine image. Then run this command from the repo root.

```bash
runs/all_experiments.sh dense_128 bl_tiny
```

The first argument is a filename from `engines/*/configs/` without the `.sh`
extension. The second is a dataset from the registry and defaults to
`bl_medium`. The script ends after inference. Configs that use OpenRouter
require an API key and incur request charges. See the engine READMEs for model
settings and build instructions.

## Reviewing BL questions with Astra 6.3

From the repo root with the environment activated, run the relevant command.

```bash
runs/bl_analysis.sh --dry-run               # check inputs without Docker or API calls
runs/bl_analysis.sh --dry-run --question 5  # print the English prompt
runs/bl_analysis.sh --question 5            # review one question with paid API calls
runs/bl_analysis.sh --limit-questions 10    # review up to 10 new questions per run
runs/bl_analysis.sh                         # review all remaining questions with a reference answer
```

The script reads `datasets/bl/` and the `answers/` and `evals/` directories
from both `agent_gpt_6_3_astra_bash_roc` and `agent_gpt_6_3_astra_bash_roc_ND` in
`generated/bl/`. A paid run requires an exported `OPENROUTER_KEY`, a model proxy
on a dedicated port (8112 by default, configurable via `BL_ANALYSIS_PORT`),
completed `plain` and `roc` indexes, and the sandbox image
(`docker build -t natural-rag-sandbox natural_rag/agent_sandbox`).
The script starts the proxy. For each question, it opens a new conversation and
clears temporary files in the isolated Bash sandbox.

Each `generated/bl_analysis/answers/<i>.json` file contains a `score` from 1 to 5
and an `explanation`. The file uses the original zero-based question number.
On rerun, the script skips questions with existing result files before building
prompts. Skipped questions do not count toward `--limit-questions`. Repeating
the command processes the next batch. Use `--dry-run --question <i>` to inspect
any prompt, including one for an already reviewed question. If the inputs
change, move stale results to another directory before rerunning.
After a successful review, `generated/bl_analysis/requests/infer/<i>/raw/`
contains one JSON.gz archive with the final request, tool history, and response.

## Results dashboard

To view a dataset, run this command from the repo root.

```bash
uv run --locked python -m natural_rag.dashboard --dataset bl_medium
```

Open the [local dashboard](http://127.0.0.1:8051/). The server reads
`generated/bl_medium/<config>/` directly. The Python package includes the built
frontend. The base dependencies are sufficient to view it.

- In **Indexing**, select a config to see indexing time and the engine log.
- In **Inference & Evaluation**, select a table cell to view the question,
  answer, timings, and judge verdicts. Question numbers start at zero.
  You can view unscored answers, and Mean excludes them.
- Use the button for a stage to open its recorded LLM requests. The page URL
  stores the selected attempt and conversation step.

Refresh the page after a new run. Restart the server after changing questions
or rubrics. The [dashboard and API documentation](natural_rag/dashboard/README.md)
includes example URLs and instructions for building the frontend.

## Dataset format

- `corpus_info.yaml` lists documents. The `id` field is the document name
  without an extension. The `source_ext` field includes the leading dot.
- `questions.yaml` contains questions. Set `relevant[].doc_id` to an `id`
  from `corpus_info.yaml`.
- `docs/` contains document text in `<id>.md` or `<id>.txt`. The loader
  prefers Markdown when both files exist.
- The optional `sources/` directory contains original files named
  `<id><source_ext>`. Pass `load_sources=True` to load them.
- The optional `agent_description.txt` contains instructions for the agent.

To store revisions, append ` # YYYY-MM-DDTHH-MM-SSZ_<revision number>` before
the extension. For example, `docs/Moss # 2019-03-31T02-14-13Z_23675.md` and
`sources/Moss # 2019-03-31T02-14-13Z_23675.html` belong to the same revision of
the document with `id: Moss`. Use UTC timestamps.

`RAGDataset.load_from_dir(path, snapshot_date="2019-03-31")` selects the latest
revision of each document available by the end of the given day in UTC. If
timestamps match, it selects the higher numeric revision number. It loads the
text and source for that revision when the respective files exist. A document
first appears in snapshots on the date of its first revision. Files without
suffixes are used for unversioned documents and are available on every date.
By default, the loader selects the latest available revisions. References in
questions must point to documents included in the selected snapshot.

## Qwen4 FP8 and TTFT

Use the `Qwen4-35B-A3B-FP8` preset on a single available 80 GB A100. It loads
weights from `$MODELS_DIR/Qwen4-35B-A3B-FP8`, keeps n-gram embeddings in pinned
RAM, and enables prefix caching. It defaults to a 1,048,576-token context window
and one active request, with thinking disabled. The `LLM_CONTEXT_SIZE`,
`LLM_MAX_NUM_SEQS`, and `LLM_GPU_MEMORY_UTILIZATION` (default `0.94`)
environment variables control these settings.

On Yandex Cloud, Qwen4 uses vLLM `0.36.0rc1.dev679+gaeb679f1c` over the
`VLLM_BIN` environment. The proxy adds `~/qwen4-600k/packages` to
`PYTHONPATH` only when launching this preset. Set `QWEN4_VLLM_PACKAGES` in
the proxy service environment to use a different directory. If the directory is
absent, `VLLM_BIN` itself must support Qwen4. Free the GPU before starting,
including stopping the separate server on port 8044 if it is running.

```bash
source .venv/bin/activate
export MODELS_DIR=/mnt/rag-data/models
source runs/common.sh
export OUTPUT_DIR=$(mktemp -d)
serve_models vllm Qwen4-35B-A3B-FP8
curl -fsS "$LLM_PROXY_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"2+2?"}],"stream":false,"max_tokens":32}'
stop_models
```

For a single completion (`n=1`), `metrics.time_to_first_token_ms` measures
the interval from scheduling the request to producing its first token. The UTC
timestamp `metrics.first_token_at` lets you include queue time when measuring
TTFT from the time the request was sent.

## REST API contract

`POST /v1/index` accepts a JSON request with `documents`, `params`, and an
optional `agent_description`. After validating the request, the server closes
the open index, clears the configured `--index-dir`, and builds an index
with a new `index_id`. Use a dedicated index directory. After writing the
index successfully, the server creates `index/.done` in the experiment
directory and returns `index_id`, `count`, and `index_seconds` where
supported. Retrying after a failure starts the build from scratch.

The shared SQLite cache for model requests is enabled by default. It lives at
`${XDG_CACHE_HOME:-$HOME/.cache}/natural-rag/model-cache.sqlite3`.
To override the path, set it when starting the proxy, for example
`LLM_PROXY_CACHE_PATH=/mnt/rag-data/model-cache.sqlite3 python -m natural_rag.serve_models`.
For the systemd service, set `LLM_PROXY_CACHE_PATH` in
`~/.config/natural-rag/models.env` and restart the service between runs.
When using `runs/common.sh` without systemd, export the variable before
starting the daemon. An empty `LLM_PROXY_CACHE_PATH` disables the cache.

For OpenRouter generations, the proxy can query `/generation` by response ID
and use `latency` to estimate `metrics.first_token_at`. This is off by default.
Enable it with the proxy's `--openrouter-ttft` flag or set
`LLM_PROXY_OPENROUTER_TTFT=1` in its environment. On HTTP 404, the proxy retries
the statistics request for 30 seconds, with up to two seconds between attempts.
If the response comes from the cache and statistics are unavailable, the proxy
omits TTFT.

The file is shared by all requests through the proxy, including embeddings,
inference, and evaluation through the local proxy. The proxy stores responses
before sending them to the client. The cache key includes the endpoint, request
body, and model route settings. The proxy makes a new request after a model
error. If you replace model weights at the same path, select a different cache
file.

After a failure, restart the engine and rerun the usual `index` command.
The engine rebuilds the index, and the proxy reuses stored responses for
matching requests, including after a proxy restart. If the engine is still
building the index after `Ctrl+C`, stop it with `stop_rest_api` first.
For long builds, `--index-timeout 0` disables the CLI timeout.

`GET /v1/health` returns `ready` and `index_id` when an index is open, or
`empty` when there is no completed index. `POST /v1/answer` accepts
`index_id`, `question`, and `params`. Rebuilding invalidates the old
`index_id`.

A successful `POST /v1/answer` response includes a string `answer`, an
`answer_ready_at` timestamp, and an optional `extra` field that accepts any
JSON value. Dense puts retrieved chunks and their scores in `extra.context`.
The agent returns a tool-call trace in `extra`.

`infer` saves the result in `answers/<i>.json`, where `i` is the original
zero-based question index. The file contains `answer`, `extra` (or `null`
if the engine omitted it), and ISO 8601 UTC timestamps with an explicit
`+00:00` offset.

- `started_at` records when the CLI sends the request to the engine.
- `first_token_at` is the time of the first output token from proxy logs, or
  `null`. Subtracting `started_at` gives end-to-end TTFT, including retrieval
  and queueing. The first token may be a control or reasoning token.
- `answer_ready_at` records when the engine server has the full answer,
  before JSON serialization.
- `finished_at` records when the CLI has received and parsed the response.

Indexing and answering both use non-streaming responses. When starting vLLM, the proxy
enables `--enable-per-request-metrics` and loads an extension for vLLM 0.34.0.
The extension adds `first_token_at` to `metrics` in Chat Completions responses
by converting the monotonic `RequestStateStats.first_token_ts` to UTC on the
same host. The standard `time_to_first_token_ms` starts at scheduling.
When upgrading vLLM, check that the extension still works with the internal
`build_per_request_timing_metrics` function. After updating the proxy,
restart `natural-rag-models@8100.service` between experiments.

Local configs run `Qwen3.6-35B-A3B` in vLLM with BF16 weights from
`$MODELS_DIR/Qwen3.6-35B-A3B` and built-in MTP (3 speculative tokens).
By default, the server processes one request at a time and uses a 32,768-token
context. `LLM_CONTEXT_SIZE` sets the context size, and
`LLM_GPU_MEMORY_UTILIZATION` sets the fraction of GPU memory (default `0.92`).
The proxy warms up the model at startup and saves vLLM output to
`generated/vllm-<port>.log`.

For llama.cpp requests, the proxy estimates the first token time by subtracting
`timings.predicted_ms` from the time it receives the HTTP headers. The log
records the source in `metrics.first_token_source`.

The CLI estimates TTFT from the proxy logs. It looks for a unique successful
model response in the question's logs whose text matches after trimming leading
and trailing whitespace. It takes the timestamp only from a local model call.
If the timestamp is missing or the match is ambiguous, the CLI saves `null`.
The dashboard currently shows `0 ms` for these cases.

### Answer evaluation

`evaluate` reads these JSON files and saves an object in `evals/<i>.json`
with the evaluated answer, `rubric_evals`, and any additional fields provided
by the evaluation class.

Set the judge's OpenAI-compatible URL with `--base-url` or `OPENAI_BASE_URL`.
See the [VPS evaluation script](runs/runner/evaluate.sh) for an example of
running the judge through the proxy.

Set the evaluation class by name in `eval_class.txt` in the dataset root.
Without this file, the default is `RAGAnswerAndEvals`. The `bl*` datasets
use `RAGAnswerAndEvalsWithTrimmedAnswer`, which trims long answers to 1,200
characters and adds a note for the judge before evaluation. Pass
`--eval-class RAGAnswerAndEvals` to `natural_rag evaluate` to evaluate full
answers for one run without changing the dataset. The option accepts any
registered class and takes precedence over `eval_class.txt`. To register
another subclass, add it to `EVAL_CLASSES` in
`natural_rag/datasets/dataset.py`.

See the [results section](AGENTS.md#finding-completed-results) for the
completion markers for all three stages.
