# AGENTS.md — Instructions for agents working on natural_rag

Russian is the project's working language. This research framework compares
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
| `examples/` | Runnable examples of the shared HTTP client |
| `datasets/` | YAML benchmarks with `corpus_info.yaml`, `questions.yaml`, and `docs/` |
| `notebooks/` | Notebooks for preparing the BL corpus |
| `legacy/` | Original BL questions before cleanup |
| `generated/` | Run outputs in explicitly configured directories, ignored by Git |

The root README covers getting started, datasets, evaluation and reports, the
HTTP contract, and connecting your own server. See `engines/<engine>/README.md`
for engine setup and parameters, and use `--help` for the full list of CLI flags.
See `engines/<engine>/analysis/README.md` for run diagnostics when the engine
has a dedicated guide. `plan.md` contains the migration plan. Keep working
commands current in the READMEs and runnable examples.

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

For indexing and inference, run
[`runs/all_experiments.sh`](runs/all_experiments.sh) `CONFIG [DATASET]`.
You can also run the stages separately in one Bash session.

1. The script starts the model proxy, selects a dataset, and sources the engine
   config. `runs/set_paths.sh` sets paths for the dataset and config.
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

## Adding an experiment config

First read the [experiment script](runs/all_experiments.sh) and the
[shared functions](runs/common.sh). Check flags, variable names, and container
paths against the target engine's `serve.py`, `Dockerfile`, and README.

1. Create `engines/<engine>/configs/<CONFIG_NAME>.sh`. The filename without
   `.sh` must match `CONFIG_NAME`. When sourced, the file must set a
   repository-wide unique `CONFIG_NAME` and define `run_rest_api`. Start
   processes only when that function is called. Declare its variables with
   `local` so settings do not leak into the next experiment in the same Bash
   session.
2. In `run_rest_api`, call `prepare_rest_api "$image" || return`, prepare the
   models, and finish by calling `start_engine` with the server arguments.
   Propagate failures from intermediate steps with `|| return`, including
   during manual runs without `set -e`.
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
example `USE_INDEX=(dense_512:/index bm25:/bm25 llms:/llms)`. Specify each
index's direct owner and use distinct container paths. Set `INDEX_ONLY=1`
for configs that skip inference and evaluation. See
[shared indexes](engines/shared/README.md).

`set_paths.sh` sets paths relative to `generated/$DATASET_NAME/$CONFIG_NAME`.
Keep the index in `INDEX_DIR` (`/index` in the container) and the engine's
cache, logs, and temporary files in a separate `WORK_DIR` (`/work`). Both
directories persist after shutdown. For `infer` and `evaluate`, pass
`--answers "$ANSWERS_DIR"`. For verdicts, pass `--out "$EVAL_DIR"` (the
`evals/` directory). Keep the answers directory and its contents when starting
`infer`, including when running through experiment scripts. `infer` writes
answers for the selected questions atomically using their original numbers.
It preserves the other answers. `evaluate` updates verdicts. Use different
`CONFIG_NAME` values to keep results for multiple variants.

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

The `Qwen3.6-35B-A3B` preset uses `VLLM_BIN` to start vLLM with native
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

Watch model loading in another terminal with `tail -f generated/vllm-8000.log`.
The proxy forwards OpenAI-compatible requests with JSON Schema and saves
`metrics.first_token_at` in HTTP logs.

The CLI chooses the log directory. Before indexing, it sends
`POST /admin/logging` with `{"directory":"index/raw"}`. Before each inference
question, it sends `{"directory":"infer/42/raw"}` with the original question
number. When using the local proxy, `evaluate` checks the answers, clears
`requests/evaluate/`, and sets the
`evaluate/{header:X-Natural-RAG-Question-Index}/raw` template. The proxy
expands `{header:Header-Name}` components for each HTTP request individually,
including during parallel evaluation. Paths are relative to
`generated/$DATASET_NAME/$CONFIG_NAME/requests/`. Rerunning a stage clears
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

## Finding completed results

Look in `generated/` at the repository root on the machine that ran the
experiment. Git ignores these files. Each stage creates its own empty
completion marker under `generated/<dataset>/<config>/` after successfully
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
| `evaluate` | `evals/.done` | `evals/<i>.json` with the rubric verdict |

In a normal run, the CLI writes `index.log` and `index_timing.json` next to
`index/`. The JSON contains UTC `started_at` and `finished_at` timestamps
and the indexing request's `status`. For each processed question, the CLI
writes `answers/<i>/infer.log`. Logs capture engine output during the
request and the outcome as seen by the CLI. Repeating a request updates only
its own log. When running the CLI manually, pass `index --run-dir <directory>`.
Launching through `runs/common.sh` enables engine output capture.

For a run with `use_index.txt`, check `index/.done` for every owner listed in
the file. For `INDEX_ONLY=1`, the run's own `index/.done` is sufficient. Other
configs also need `answers/.done` and `evals/.done` to count as complete.

Start the [dashboard](natural_rag/dashboard/README.md) from the project root
with `python -m natural_rag.dashboard --dataset bl_medium`. Each summary
request rescans only `generated/<dataset>/`. The indexing view can show a run
as soon as its directory has indexing artifacts. Completion requires an
`index/.done` marker. The quality table includes answer files when
`answers/.done` exists and verdicts when `evals/.done` exists. The dashboard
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
caches from `generated/<dataset>/<config>/` on each machine where you replaced
results. If recomputing or copying results preserves the `.done` marker's
`mtime`, follow these rules even if you replaced only one question.

| Files manually replaced, added, or removed | Cache files to delete if present |
|---|---|
| `answers/i.json` or archives under `requests/infer/i/raw/` | `dashboard_summary.json` and `infer_ttft.json` |
| Only `answers/i/infer.log` | `dashboard_summary.json` |
| Only `evals/i.json` or archives under `requests/evaluate/i/raw/` | `dashboard_summary.json` |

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
  (gpt-4o-mini) and anthropic/claude-haiku-5.5 (medium reasoning) as the judge.
  This isolates differences in graph construction quality.
- **Code checks without API charges** use
  `python -m unittest discover -s tests/smoke`. The smoke tests start local
  HTTP servers on `127.0.0.1`. In the Codex network sandbox, run the command
  with `sandbox_permissions: "require_escalated"` from the start to avoid
  `PermissionError: [Errno 1] Operation not permitted` when opening a socket.
