# AGENTS.md — Instructions for agents working on natural_rag

This research framework compares
GraphRAG engines and baselines without graphs on QA benchmarks.

Run all commands from the repository root.

## Repository layout

| Path | Purpose |
|---|---|
| `natural_rag/datasets/` | Engine-independent data models (`data.py`), YAML dataset loading (`dataset.py`), and benchmark registry (`benchmarks.py`) |
| `natural_rag/rest_api_rag/` | Shared HTTP client (`client.py`) and server (`server.py`), both using the Python standard library |
| `natural_rag/` | CLI for indexing and inference, atomic artifact writes, evaluation, reports, and the dashboard |
| `natural_rag/serve_models/` | Model proxy and management of llama.cpp and vLLM servers |
| `engines/` | Adapters, canonical runners, and engine-specific utilities. This directory organizes files outside the Python package. |
| [`runs/`](runs/) | Experiment launcher, queue dashboard, Bash functions, and result paths |
| [`tests/`](tests/) | Project tests |
| `datasets/` | YAML benchmarks with `corpus_info.yaml`, `questions.yaml`, and `docs/` |
| `prepare_dataset/` | Utilities for preparing and reviewing BL datasets |
| `notebooks/` | Notebooks for preparing the BL corpus |
| `legacy/` | Original BL questions before cleanup |
| `generated/` | Run outputs in explicitly configured directories, ignored by Git |

The [root README](README.md) introduces the benchmark and reports results.
Use the [shared index guide](engines/shared/README.md) for combined retrieval
and the [dense](engines/shared/dense.md), [BM25](engines/shared/bm25.md),
[agent](engines/shared/agent.md), [hierarchical](engines/hierarchical/README.md),
and [no-corpus](engines/nocorpus/README.md) guides for individual baselines.
See `engines/<engine>/README.md` for setup and parameters, `--help` for CLI
flags, and `engines/<engine>/analysis/README.md` for run diagnostics where
available. Keep working commands current in the guides and examples.

## Engine layout, imports, and entry points

Each engine's HTTP entry point is `engines/<engine>/serve.py`. Use the following
structure in the engine directory.

- `components/` holds Python modules used directly or indirectly by the
  current server, including index building and answer generation.
- `configs/` holds Bash experiment configs loaded via `source`.
- `analysis/` holds scripts and helper modules for analyzing runs and their
  artifacts, such as retrieval quality reports.
- `extensions/` holds standalone tools outside the current server pipeline,
  such as model training scripts.

Create these subdirectories as their code is added. When moving server modules,
update imports, `Dockerfile`, and `.dockerignore`.

Keep `engines/` outside the Python package. Do not create `engines/__init__.py`,
use `engines.<engine>...` imports, or add it to setuptools. Run the server by
its path, `engines/<engine>/serve.py`, and import engine modules from
`components` without relative imports.

Use absolute imports for shared modules from `natural_rag.rest_api_rag` and
`natural_rag.utils`.

The evaluation CLI uses `natural_rag.datasets` and `natural_rag.rest_api_rag`.
Server adapters inherit from `EngineServer` and implement `health()`,
`build(request)`, and `answer(request)`. Keep engine-specific imports out of
shared code.

## Running engines on datasets

Use the [experiment dashboard](runs/runner/README.md) for the full pipeline.
If inference stops, click **Resume** to reuse the saved index. The runner
queues evaluation separately on the VPS.

For manual indexing and inference, activate `.venv`, configure the proxy and
build the engine image. Run [`runs/all_experiments.sh`](runs/all_experiments.sh)
with `CONFIG MODEL_PRESET [DATASET]`, for example `runs/all_experiments.sh 'dense 128' 'Qwen 3.6 35B' bl_tiny`.
Use the config filename without `.sh`. Names can contain internal spaces and plus signs.
Quote each config and preset argument, the `CONFIG_NAME` value and each
`USE_INDEX` entry containing spaces, e.g. `USE_INDEX=("my index:/index")`.
The dataset defaults to `DATASET_NAME`
or `bl_medium` when unset. The script ends after inference for configs that
generate answers. OpenRouter requests require an API key and incur charges. You can also run the stages
separately in one Bash session.

1. The script starts the model proxy, selects a dataset, and sources the engine
   config. Call `load_model_preset "$preset" "$config_path"` after sourcing
   the config and before sourcing `runs/set_paths.sh`. The latter resolves
   output paths and any shared indexes.
2. The config's `run_rest_api` function registers models with the proxy, starts
   the engine in Docker, and waits for the HTTP API to become ready. The proxy
   routes engine requests to local models in llama.cpp or vLLM, or to OpenRouter.
3. The `natural_rag` CLI uses the HTTP API to send documents to the engine for
   indexing (`index`), then asks questions and saves answers (`infer`). Between
   stages, the runner copies the index to the VPS and checks `index/.done`.
   Skip `index` if you already have a completed index.
4. The runner copies answers to the VPS and releases the A100. On the VPS,
   `runs/runner/evaluate.sh` connects the judge through a separate proxy.
   `evaluate` reads the saved answers and sends them to the judge for grading
   against the dataset rubrics. The dashboard checks
   [completion for each stage](#finding-completed-results) independently.

For CLI commands, pass `--dataset "$DATASET_NAME"` to select a registry entry or
`--dataset-path` to select a directory. For smoke runs, pass the same
`--limit-docs N` to `index` and `infer`. To cap the number of answers, pass
`--limit-questions N` to `infer`.

## REST API contract

`POST /v1/index` accepts a JSON request with `documents`, `params`, and an
optional `agent_description`. After validating the request, the server closes
the open index, clears the configured `--index-dir`, and builds an index
with a new `index_id`. Use a dedicated index directory. After writing the
index successfully, the server creates `index/.done` in the experiment
directory and returns `index_id`, `count`, and `index_seconds` where
supported. Retrying after a failure starts the build from scratch.

After a failure, restart the engine and rerun the usual `index` command.
The engine rebuilds the index, and the proxy reuses stored responses for
matching requests, including after a proxy restart. If the engine is still
building the index after `Ctrl+C`, stop it with `stop_rest_api` first.
For long builds, `--index-timeout 0` disables the CLI timeout.

`GET /v1/health` returns `ready` and `index_id` when an index is open, or
`empty` when there is no completed index. `POST /v1/answer` accepts
`index_id`, `question`, and `params`. The optional `answer_input` in health must match the field selected by
`infer --answer-input`. Both `context` and `documents` send the `context` field. It selects one additional top-level field for
`/v1/answer`, either `context` (an array of document excerpts) or
`reference_answer` (one non-empty string). Omit both by default.
See [oracle and reference answers](engines/nocorpus/README.md#dataset-baselines).
Rebuilding invalidates the old
`index_id`.

A successful `POST /v1/answer` response includes a string `answer`, an
`answer_ready_at` timestamp, and an optional `extra` field that accepts any
JSON value. Dense puts retrieved chunks and their scores in `extra.context`.
The agent returns a tool-call trace in `extra`.

## Model presets

Define experiment presets in [model_presets.yaml](engines/model_presets.yaml).
Set all five model IDs in `_default`. Each named preset lists only its
overrides. Use `{}` to inherit all five defaults. Only named presets are
selectable. Choose the algorithm and generation settings in the config.
Use a new preset name when changing models so existing results retain their
meaning. For example, compare `nocorpus` with `Sol 6.2` and
`Astra 6.3`. Both runs have an 8,192-token output limit.
The 4,096-token limit in `agentB llms` applies to each generation step.

Use `runs/all_experiments.sh oracle 'Qwen 3.6 35B' bl_medium` for annotated context.
Use `oracle_docs` for full documents from the same annotations.
For reference answers use `runs/all_experiments.sh reference_answer None bl_medium`. The special
name `None` is reserved for `reference_answer`. The evaluation judge is separate from the
five pipeline roles.

## Adding an experiment config

When renaming a config, update links, names, commands and result paths in
the root [README.md](README.md) and any affected engine or dashboard READMEs.
Encode spaces as `%20` and plus signs as `%2B` in link targets and quote names in shell commands.

First read the [experiment script](runs/all_experiments.sh) and the
[shared functions](runs/common.sh). Check flags, variable names, and container
paths against the target engine's `serve.py`, `Dockerfile`, and README.

1. Create `engines/<engine>/configs/<CONFIG_NAME>.sh`. The filename without
   `.sh` must match `CONFIG_NAME`. When sourced, the file must set a
   repository-wide unique `CONFIG_NAME` and define `run_rest_api`. Start
   processes only when that function is called. Declare its variables with
   `local` so settings do not leak into the next experiment in the same Bash
   session. Declare all five flags as literal assignments, one per line.
   For example, a dense pipeline with reranking uses

   ```bash
   USE_INDEXING_LLM=0
   USE_INDEXING_HEAVY_LLM=0
   USE_INFERENCE_LLM=1
   USE_EMBEDDER=1
   USE_RERANKER=1
   ```

   Include roles used by shared and build-only inputs. Write a single-quoted
   `CONFIG_DESCRIPTION` describing the algorithm. The dashboard adds the
   selected models and judge. Add the config name to `config_groups` in
   [dashboard_metainfo.yaml](engines/dashboard_metainfo.yaml).
2. In `run_rest_api`, call `prepare_rest_api "$image" || return`, prepare the
   models, and finish by calling `start_engine` with the server arguments.
   Propagate failures from intermediate steps with `|| return`, including
   during manual runs without `set -e`.
   - Use `serve_llm "$INFERENCE_LLM" || return` for answer generation,
     or pass `"$INDEXING_LLM"` or `"$INDEXING_HEAVY_LLM"` for indexing.
     The optional second argument selects a local mode such as `tools` or
     `thinking`. Use `"$EMBEDDER"` and `"$RERANKER"` for the other roles.
   - Each call to `serve_models` registers one model. For local models,
     specify a backend and a preset name from
     [serve_models/presets.py](natural_rag/serve_models/presets.py).
     For example, call `serve_models vllm Qwen3.6-35B-A3B-BF16 || return`, then
     `serve_models vllm gte-multilingual-base-FP16 || return`.
     For llama.cpp, use `serve_models llamacpp Qwen3.6-35B-A3B-Q4_K_M || return`.
     Pass the engine the name in the `model` field or the alias set with
     `--alias`. To use Qwen tool calling in vLLM, use the
     `Qwen3.6-35B-A3B-BF16-thinking` preset.
   - The preset's `path` field identifies a vLLM directory or a GGUF file
     relative to `MODELS_DIR`. Multiple presets may share a path. To override
     settings, use `LLM_MODEL_PATH`, `LLM_PORT`, `LLM_GPUS`, and their
     `EMBEDDING_*` equivalents. To run two presets for the same model at the
     same time, give them different ports and aliases.
   - For OpenRouter, set `OPENROUTER_KEY` and call
     `serve_models openrouter "$model" || return` with the full provider and
     model ID. Register auxiliary models as well. You can set
     `OPENROUTER_PROXY` for outbound requests to OpenRouter.
   - Pass `"$LLM_PROXY_URL/v1"` to the engine as the base URL for generation
     and embeddings. `start_engine` passes a placeholder key to the container
     for the SDK.
3. Configure models and indexing and retrieval parameters when the container
   starts. If the target server only accepts settings in HTTP requests, add
   server-side defaults and validate them at startup. Explicit request
   parameters must keep precedence.
4. Reuse shared functions for Docker, for waiting until the API on
   `127.0.0.1:8080` is ready, for stopping with `stop_rest_api`, and for
   cleanup on error. Keep logic shared by engines in `runs/common.sh`.

Keep the stages in [runs/all_experiments.sh](runs/all_experiments.sh) as
separate commands that can be run manually. Source `runs/common.sh` once.
The [experiment dashboard](runs/runner/README.md) discovers configs
automatically. For completed indexes, declare the array on one line, for
example `USE_INDEX=('dense:/index' bm25:/bm25 llms:/llms)`. Specify each
index's direct owner and use distinct container paths. Set `INDEX_ONLY=1`
for configs that skip inference and evaluation. See
[shared indexes](engines/shared/README.md).

`set_paths.sh` sets paths relative to `generated/$DATASET_NAME/$MODEL_PRESET/$CONFIG_NAME`.
Keep the index in `INDEX_DIR` (`/index` in the container) and the engine's
cache, logs, and temporary files in a separate `WORK_DIR` (`/work`). Both
directories persist after shutdown. For `infer` and `evaluate`, pass
`--answers "$ANSWERS_DIR"`. For verdicts, pass `--out "$EVAL_DIR"` (the
`evals/` directory). Keep the answers directory and its contents when starting
`infer`, including when running through experiment scripts. `infer` writes
answers for the selected questions atomically using their original numbers.
It preserves the other answers. `evaluate` updates verdicts. Use different
config names for algorithm variants and different presets for model variants.

## HTTP model proxy and logs

Write all absolute timestamps in debug logs and run artifacts in ISO 8601 UTC
with an explicit `+00:00` offset. This applies to `started_at` in HTTP
proxy logs and `started_at` and `finished_at` in `answers/<i>.json`.
Measure relative timings, such as `timing_ms` in proxy logs, with a monotonic
clock.

`source runs/common.sh` sets the address of the `natural_rag.serve_models`
daemon to `127.0.0.1:${LLM_PROXY_PORT:-8100}`. The daemon manages llama.cpp
and vLLM servers, registers routes by the JSON `model` field, and supplies
API keys. Model management and changes to the log root require the local
service key. Run `index` and `infer` in the same shell so they inherit the
settings. `stop_rest_api` stops the engine and calls `stop_models` by
default. `stop_models` removes routes and stops local model servers. The
proxy service stays up. `source runs/serve_judge.sh` registers the model
through `serve_models` and sets `JUDGE_ARGS`. Call `stop_models` after
evaluation. For the OpenRouter backend, export `OPENROUTER_KEY` before
registering the model. Set `OPENROUTER_PROXY` if the connection to OpenRouter
requires it.

### Model request cache

The shared SQLite cache for model requests is enabled by default. It lives at
`${XDG_CACHE_HOME:-$HOME/.cache}/natural-rag/model-cache.sqlite3`.
To override the path, set it when starting the proxy, for example
`LLM_PROXY_CACHE_PATH=/mnt/rag-data/model-cache.sqlite3 python -m natural_rag.serve_models`.
For the systemd service, set `LLM_PROXY_CACHE_PATH` in
`~/.config/natural-rag/models.env` and restart the service between runs.
When using `runs/common.sh` without systemd, export the variable before
starting the daemon. An empty `LLM_PROXY_CACHE_PATH` disables the cache.

The file is shared by all requests through the proxy, including embeddings,
inference, and evaluation through the local proxy. The proxy stores responses
before sending them to the client. The cache key includes the endpoint, request
body, and model route settings. The proxy makes a new request after a model
error. If you replace model weights at the same path, select a different cache
file.

### Setting up Qwen3.6-35B-A3B BF16 + MTP on a GPU server

The server needs an NVIDIA driver, vLLM in a separate Python environment,
Docker for the engines, and a disk for model weights. On Yandex Cloud, use
`/mnt/rag-data/models`. The BF16 weights need about 72 GB of disk space.
Download them directly from Hugging Face.

```bash
export MODELS_DIR=/mnt/rag-data/models
nvidia-smi
uvx --from huggingface_hub hf download Qwen/Qwen3.6-35B-A3B \
  --local-dir "$MODELS_DIR/Qwen3.6-35B-A3B"
```

The `Qwen3.6-35B-A3B-BF16` preset uses `VLLM_BIN` to start vLLM with native
BF16 weights and the built-in MTP head for three speculative tokens. It
defaults to GPU 0, a 32768-token context, one active request, and disabled
thinking. Set the context size with `LLM_CONTEXT_SIZE`. By default, vLLM
reserves a fraction of GPU memory of `0.92` for Qwen and `0.05` for the
embedder. For configs that use the embedder, prepare weights in
`$MODELS_DIR/gte-multilingual-base`.

When starting a new experiment, `runs/runner` updates the code on Yandex Cloud
and restarts `natural-rag-models@8100.service`. If running the proxy without
systemd, stop the old process before starting the new one. Normally, the
experiment config starts the model. To test the proxy on its own, run the
following from the repository root.

```bash
source .venv/bin/activate
export MODELS_DIR=/mnt/rag-data/models
export VLLM_BIN="$HOME/.local/bin/vllm"
source runs/common.sh
export OUTPUT_DIR=$(mktemp -d /tmp/natural-rag-model-smoke.XXXXXX)
serve_models vllm Qwen3.6-35B-A3B-BF16
curl -fs "$LLM_PROXY_URL/v1/models"
curl -fs "$LLM_PROXY_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.6-35B-A3B","messages":[{"role":"user","content":"Answer in one word. What is the capital of Russia?"}],"stream":false,"max_tokens":64}'
stop_models
```

Set `LLM_GPU_MEMORY_UTILIZATION` to override the LLM memory fraction.
The proxy warms up vLLM and saves output to `generated/vllm-<port>.log`.
Watch model loading in another terminal with `tail -f generated/vllm-8000.log`.
The proxy forwards OpenAI-compatible requests with JSON Schema and saves
`metrics.first_token_at` in HTTP logs.

### Qwen4 FP8 and TTFT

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
export VLLM_BIN="$HOME/.local/bin/vllm"
source runs/common.sh
export OUTPUT_DIR=$(mktemp -d)
serve_models vllm Qwen4-35B-A3B-FP8
curl -fsS "$LLM_PROXY_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"2+2?"}],"stream":false,"max_tokens":32}'
stop_models
```

### Request logging

The CLI chooses the log directory. Before indexing, it sends
`POST /admin/logging` with `{"directory":"index/raw"}`. Before each inference
question, it sends `{"directory":"infer/42/raw"}` with the original question
number. When using the local proxy, `evaluate` checks the answers, clears
`requests/evaluate/<judge>/` for the selected preset, and sets the
`evaluate/<judge>/{header:X-Natural-RAG-Question-Index}/raw` template. The proxy
expands `{header:Header-Name}` components for each HTTP request individually,
including during parallel evaluation. Paths are relative to
`generated/$DATASET_NAME/$MODEL_PRESET/$CONFIG_NAME/requests/`. Rerunning a stage clears
its subdirectory. A value of `null` in `directory` stops recording. The proxy
captures the path when it accepts the request and waits for pending writes
when switching directories. It saves each attempt in a separate JSON.gz file
with the request and response bodies, selected headers, status, errors, UTC
timestamps, and millisecond offsets. Embedding logs are off by default. To
enable them, set `LLM_LOG_EMBEDDINGS=full` before running. Tool calls appear in
`tool_calls` and their results in subsequent messages. The agent also records
the time spent processing tool calls in debug output.

A shared directory supports concurrent requests within one question. Finish
background model requests before the engine returns its answer. Running
inference for several questions in parallel will require propagating a trace
ID from the CLI through the engine to each model request and mapping it to a
directory in the proxy.

Experiments use `stream=false`. Measure time to first byte separately from
TTFT. TTFT requires a metric from the model server, for example in JSON or the
`X-TTFT-Ms` header. If you add streaming, forward SSE events as they arrive,
save events with monotonic offsets, handle disconnects, and assemble
`tool_calls` fragments by index.

### Time to first token

For a single completion (`n=1`), `metrics.time_to_first_token_ms` measures
the interval from scheduling the request to producing its first token. The UTC
timestamp `metrics.first_token_at` lets you include queue time when measuring
TTFT from the time the request was sent.

Indexing and answering both use non-streaming responses. When starting vLLM, the proxy
enables `--enable-per-request-metrics` and loads an extension for vLLM 0.34.0.
The extension adds `first_token_at` to `metrics` in Chat Completions responses
by converting the monotonic `RequestStateStats.first_token_ts` to UTC on the
same host. The standard `time_to_first_token_ms` starts at scheduling.
When upgrading vLLM, check that the extension still works with the internal
`build_per_request_timing_metrics` function. After updating the proxy,
restart `natural-rag-models@8100.service` between experiments.

For llama.cpp requests, the proxy estimates the first token time by subtracting
`timings.predicted_ms` from the time it receives the HTTP headers. The log
records the source in `metrics.first_token_source`.

For OpenRouter generations, the proxy can query `/generation` by response ID
and use `latency` to estimate `metrics.first_token_at`. This is off by default.
Enable it with the proxy's `--openrouter-ttft` flag or set
`LLM_PROXY_OPENROUTER_TTFT=1` in its environment. On HTTP 404, the proxy retries
the statistics request for 30 seconds, with up to two seconds between attempts.
If the response comes from the cache and statistics are unavailable, the proxy
omits TTFT.

## Finding completed results

Look in `generated/` at the repository root on the machine that ran the
experiment. Git ignores these files. Each stage creates its own empty
completion marker under `generated/<dataset>/<model_preset>/<config>/` after successfully
writing its results. Rerunning a stage removes its previous marker. `index`
builds the index from scratch, and `infer` preserves prior answers.

To copy the entire `generated/` tree from Yandex Cloud to the VPS, use
`/home/oleg/workdir/yascp`. For individual runs, use `rsync -a`. Preserve
symlinks between results, including relative links to shared indexes. Do not
use `scp -r` or `rsync -L` to transfer results. `yascp` copies the contents of
dataset directories linked to the server's data disk and preserves symlinks
inside those directories.

| Stage | Completion marker | Result location |
|---|---|---|
| `index` | `index/.done` | `index/` |
| `infer` | `answers/.done` | `answers/<i>.json` with the answer, extra data, and request timing |
| `evaluate` | `evals/<judge>/.done` | `evals/<judge>/<i>.json` with the rubric verdict |

In a normal run, the CLI writes `index.log` and `index_timing.json` next to
`index/`. The JSON contains UTC `started_at` and `finished_at` timestamps
and the indexing request's `status`. For each processed question, the CLI
writes `answers/<i>/infer.log`. Logs capture engine output during the
request and the outcome as seen by the CLI. Repeating a request updates only
its own log. When running the CLI manually, pass `index --run-dir <directory>`.
Launching through `runs/common.sh` enables engine output capture.

For a run with `use_index.txt`, check `index/.done` for every owner listed in
the file. Each line is a `preset/config` path relative to the dataset.
The runner can [reuse indexes across presets](runs/runner/README.md#reusing-indexes-across-presets)
when the indexing roles match. For `INDEX_ONLY=1`, readiness of the local
or shared index is sufficient. Other
configs also need `answers/.done` and `evals/<judge>/.done` to count as complete.

### Answer files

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

The CLI looks for a unique successful response whose text matches the final
answer after trimming whitespace. It skips tool calls. Only uncached local,
llama.cpp and OpenRouter responses with valid timestamps qualify. Missing
or ambiguous matches leave `first_token_at` null. The dashboard computes
TTFT independently from the last inference archive for the question and
ignores cache hits and timestamps outside the request interval.

### Answer evaluation

`evaluate` reads these JSON files and saves an object in `evals/<judge>/<i>.json`
with the evaluated answer, `rubric_evals`, and any additional fields provided
by the evaluation class.

Pass `--judge-preset <judge>` to select a key from
[judge_presets.yaml](engines/judge_presets.yaml). The default comes from
`default_judge` in [dashboard_metainfo.yaml](engines/dashboard_metainfo.yaml).
Set `reasoning` to the judge's `reasoning_effort` or `null` to omit the parameter.
Set `display_name_short` for the table and `display_description` for the tooltip.
Pass the parent `evals/` as `--out`. The CLI appends the judge key.
Use `haiku_5_5_no_trim` to evaluate full answers on BL. The other presets
use `default_for_dataset`, which reads the dataset's evaluation class.

Set the judge's OpenAI-compatible URL with `--base-url` or `OPENAI_BASE_URL`.
See the [VPS evaluation script](runs/runner/evaluate.sh) for an example of
running the judge through the proxy.

Set the evaluation class by name in `eval_class.txt` in the dataset root.
Without this file, the default is `RAGAnswerAndEvals`. The `bl*` datasets
use `RAGAnswerAndEvalsWithTrimmedAnswer`, which trims long answers to 1,200
characters and adds a note for the judge before evaluation.
For standalone evaluations, explicit `--judge-model` or `--eval-class` options
write directly to `--out` and cannot be combined with `--judge-preset`. Pass
`--eval-class RAGAnswerAndEvals` to `natural_rag evaluate` to evaluate full
answers for one run without changing the dataset. The option accepts any
registered class and takes precedence over `eval_class.txt`. To register
another subclass, add it to `EVAL_CLASSES` in
`natural_rag/datasets/dataset.py`.

### Results dashboard

Start the [dashboard](natural_rag/dashboard/README.md) from the project root
with `uv run --locked python -m natural_rag.dashboard --dataset bl_medium`.
Open the [local dashboard](http://127.0.0.1:8051/). The Python package
includes the built frontend. **Indexing** shows elapsed time and engine
logs. Select a **Quality** cell to inspect the question, answer, timings
and verdicts. The mean requires scores for all questions with rubrics.
Use the stage buttons to inspect recorded model requests. The URL preserves
the selected attempt and conversation step. See the dashboard guide for
example URLs and frontend build instructions.

Each summary
request rescans only `generated/<dataset>/`. The indexing view can show a run
as soon as its directory has indexing artifacts. Completion requires an
`index/.done` marker. The quality table includes answer files when
`answers/.done` exists and verdicts when `evals/<judge>/.done` exists. The dashboard
can show answer text from the evaluation when the original answer is missing.
Question numbers remain zero-based. Refresh the page to reload run data.
Restart the server to reload questions and rubrics.

The Vue interface lives in `natural_rag/dashboard/frontend/`. After frontend
changes, run `npm --prefix natural_rag/dashboard/frontend run build` and the
frontend tests. Commit updated `dashboard/static/` files with the sources.

A marker corresponds to the stage's last successful run. After rebuilding an
index, run `infer` for all questions and rerun `evaluate` so the verdicts
reflect the new answers.

### Cache invalidation for individual results

After writing corrected files and before refreshing the dashboard, delete the
caches from `generated/<dataset>/<model_preset>/<config>/` on each machine where you replaced
results. If recomputing or copying results preserves the `.done` marker's
`mtime`, follow these rules even if you replaced only one question.

| Files manually replaced, added, or removed | Cache files to delete if present |
|---|---|
| `answers/i.json` or archives under `requests/infer/i/raw/` | `dashboard_summary.json` and `infer_ttft.json` |
| Only `answers/i/infer.log` | `dashboard_summary.json` |
| Only `evals/<judge>/i.json` or archives under `requests/evaluate/<judge>/i/raw/` | `dashboard_summary.json` |

If you change an answer's text, re-evaluate it. If you change both stages,
delete both caches after all edits. Keep `index_ttft.json` and
`graph_stats.json` for these changes. On a normal rerun, an updated
`.done` timestamp refreshes the summary automatically. With the same
`answers/.done` timestamp and set of answers, the Timings table uses
`infer_ttft.json` directly without checking the archives. With a new
`answers/.done` timestamp, it checks answer times and the name, size, and
modification time of the last archive. If replacing results may have
preserved those attributes, delete `infer_ttft.json` even with a new
`answers/.done` timestamp.

## Benchmarks

The registry lives in `natural_rag/datasets/benchmarks.py`. It maps names to
paths, languages, counts, and flags. Run
`python -m natural_rag.datasets.benchmarks` to print the table.
`RAGDataset.load_from_dir(path)` loads a YAML dataset directory containing
`corpus_info.yaml`, `questions.yaml`, and `docs/`.

### Dataset format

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

## Reviewing BL questions with Astra 6.3

From the repo root with the environment activated, run the relevant command.

```bash
prepare_dataset/bl_analysis.sh --dry-run               # check inputs without Docker or API calls
prepare_dataset/bl_analysis.sh --dry-run --question 5  # print the English prompt
prepare_dataset/bl_analysis.sh --question 5            # review one question with paid API calls
prepare_dataset/bl_analysis.sh --limit-questions 10    # review up to 10 new questions per run
prepare_dataset/bl_analysis.sh                         # review all remaining questions with a reference answer
```

The script reads `datasets/bl/` and the `answers/` and `evals/<default_judge>/` directories
from both `agentB roc` and `agentB roc ND` in
`generated/bl/Astra 6.3/`. A paid run requires an exported `OPENROUTER_KEY`, a model proxy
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

Use `prepare_dataset/bl_analysis.sh --relevant --dry-run --question 5` to preview
the source review. Drop `--dry-run` for a paid run. The same question and batch
options apply. This mode needs only the plain index for Bash access. It sends
the complete YAML sample and every cited wiki page to Astra, without agent
answers or evaluations. Questions with reference answers but no citations
start with an empty source list.

`generated/bl_analysis/relevant/answers/<i>.json` contains `edited_relevant`
(original and additional sources grouped by `file`, with phrases in `loc`)
and `problem` (an English description of a serious grading error or JSON null).
An empty `loc` denotes a whole page. New phrases must occur verbatim in the file.

With the `runner` extra installed, start the BL editor from the repository root
with `python -m prepare_dataset.bl_editor` and open [the editor](http://127.0.0.1:8053/).
Use `--port` to change the loopback port. Saving (Ctrl+S) replaces the selected
question in `datasets/bl/questions.yaml`. The editor keeps the original block for
comparison in `generated/bl_analysis/relevant/reviews/`, keyed by the saved revision.
The editor checks document IDs and locators before saving. It uses the results
dashboard's matching rules for Markdown headings, emphasis, whitespace and offsets.

## Installation

Use Python 3.12 or later. Run `uv sync --locked` from the repository root to
install support for the HTTP client, datasets, and dashboard. Add the `judge`
and `notebooks` extras as needed. The dashboard runs without Node.js.

On the VPS, the shared uv cache is at `/home/oleg/.cache/uv`. It is read-only
in the Codex filesystem sandbox. Run commands that use it, such as `uv sync`,
`uv run`, and `uv python list --only-installed`, with
`sandbox_permissions: "require_escalated"` from the start. uv creates
temporary files and locks in the cache even with `--offline`. When all
dependencies are already cached, use `--offline` to avoid network access.

Keep engine environments separate. The HTTP servers have their own lock files,
and the engine READMEs provide launch instructions. When running `serve.py`
directly in a separate environment, add the repository root to `PYTHONPATH`.
For Docker, pass `--build-context rest_api_rag=./natural_rag/rest_api_rag`.

## Working practices

- **Long runs** require stating the cost in GPU-hours and the risk beforehand
  and running a smoke test on `bl_tiny`.
- **Preflight for paid answer generation** starts by checking the bundle or
  index and prefixes without API calls. Then choose a safe hop depth before
  starting generation. See the engine documentation for the procedure and
  commands.
- **Line endings** stay LF for `*.sh` through `.gitattributes`.
- **Model selection** uses one LLM to answer questions across all engines
  in controlled comparisons. The main BL runs use Qwen3.6-35B-A3B for answers
  and `anthropic/claude-haiku-5.5` as the judge (see [judge setup](runs/serve_judge.sh)).
- **Code checks without API charges** use
  `python -m unittest discover -s tests/smoke`. The smoke tests start local
  HTTP servers on `127.0.0.1`. In the Codex network sandbox, run the command
  with `sandbox_permissions: "require_escalated"` from the start to avoid
  `PermissionError: [Errno 1] Operation not permitted` when opening a socket.
