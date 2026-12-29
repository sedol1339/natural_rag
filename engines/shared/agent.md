# Agent over the source corpus

The `engines/shared/serve.py` engine implements Chat Completions with
function calling. The `agentB thinking`, `agentG thinking`, and
`agentP thinking` configs run `Qwen3.6-35B-A3B` through vLLM with
the `Qwen3.6-35B-A3B-BF16-thinking` preset, MTP, thinking enabled, and
support for `tool_choice=auto`. Set `MODELS_DIR` to the local checkpoint
directory. Override the Qwen weights directory with `LLM_MODEL_PATH` or
the port with `LLM_PORT` (defaults to 8000).

## Build and run

On Linux with Docker and the project environment active, run these
commands from the repository root.

```bash
docker build -t natural-rag-sandbox natural_rag/agent_sandbox
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag \
  --build-context agent_sandbox=./natural_rag/agent_sandbox \
  -t natural-rag-shared engines/shared
# Test with a local stub without calling external providers
python tests/shared/docker_smoke.py
```

To run with local Qwen3.6-35B-A3B, use the following commands.

```bash
export MODELS_DIR=/mnt/rag-data/models
runs/all_experiments.sh plain 'Qwen 3.6 35B' bl_tiny
source runs/common.sh
DATASET_NAME=bl_tiny
config='engines/shared/configs/agentB thinking.sh'
source "$config"
load_model_preset 'Qwen 3.6 35B' "$config"
source runs/set_paths.sh
run_rest_api
python -m natural_rag infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --limit-questions 2
stop_rest_api
```

For a full evaluation, omit `--limit-questions`. To start inference, run
`runs/all_experiments.sh 'agentB thinking' 'Qwen 3.6 35B'`. When running manually, call
`stop_rest_api` even if the client returns an error.

| Config | Tools and model settings |
|---|---|
| agentG thinking | grep (rg regular expressions), read_file, list_files |
| [agentG full thinking](configs/agentG%20full%20thinking.sh) | Same tools, with the full source corpus before the question |
| [agentG prose thinking](configs/agentG%20prose%20thinking.sh) | Same tools, with prose paragraphs from the source corpus before the question |
| agentG tools | grep, read_file, list_files with thinking disabled and a mandatory first tool call |
| agentB thinking | Bash with rg, grep, sed, awk, jq, and standard utilities |
| agentB tools | Bash, Qwen with thinking disabled, mandatory first tool call |
| agentB dense tools | Same as agentB tools, with the top ten Dense chunks before the first Bash call |
| agentB dense+ thinking bm25 | Dense + BM25 with reranking, Bash and search, thinking enabled, tool_choice=auto |
| agentB dense+ thinking 3calls bm25 | Same retrieval, with at least three tool calls before answering (`--min-calls 3`). The inference CLI records per-question HTTP 5xx failures as empty answers and continues. |
| agentB dense+30 thinking bm25 | Same as agentB dense+ thinking bm25, with 100 candidates per retriever and 30 chunks after reranking |
| [agentB dense+ roc+ thinking bm25](configs/agentB%20dense%2B%20roc%2B%20thinking%20bm25.sh) | Same as agentB dense+ thinking bm25, with final ROCsub documents and the guide before the search results |
| [agentB dense+ thinking plus bm25](configs/agentB%20dense%2B%20thinking%20plus%20bm25.sh) | Same as agentB dense+ thinking bm25, with an expanded system prompt to verify sources and check answer completeness (`--thorough-search`) |
| [agentB dense+ thinking plus2 bm25](configs/agentB%20dense%2B%20thinking%20plus2%20bm25.sh) | Same as the plus variant, with a system prompt requesting 2–3 additional search iterations and reflection before answering (`--additional-system-prompt`) |
| agentB dense+ tools | Same as agentB tools, with the top ten Dense + BM25 chunks after reranking |
| agentB dense+ tools bm25 | Same as agentB dense+ tools, plus the search tool for additional BM25 queries |
| agentB dense tools llms | Same as agentB dense tools, with the llms.txt guide |
| agentB dense tools roc | Same as agentB dense tools llms, with topic summaries in roc/ |
| agentP thinking | Bash and a separate Python tool call |
| agentB | Bash with automatic tool choice |
| agentB llms | Bash with the corpus guide and a 4,096-token limit per step |
| agentB roc | Bash with the corpus guide and topic summaries |

With `Qwen 3.6 35B`, the `agentB tools` config uses the `Qwen3.6-35B-A3B-BF16-tools` preset.
The engine flag `--require-first-tool` sets `tool_choice=required` on the
first step of each question. Later steps use `auto`.

`--corpus-prefix full` and `--corpus-prefix prose` read the original documents
from the `plain` index in title order. The prose view omits Markdown lists,
tables, headings, and code blocks. The agent can answer directly from the
prefix or use tools to check gaps against the original documents. Select a
model with enough context for the corpus and subsequent tool results. To run
the prose variant with local Qwen4 FP8, use
`runs/all_experiments.sh 'agentG prose thinking' 'Qwen 4 35B' bl_tiny`.

The [`agentB dense tools` config](configs/agentB%20dense%20tools.sh)
requires weights at `$MODELS_DIR/gte-multilingual-base`. Build `plain`
and `dense` in advance, with 512-token chunks and an overlap of 64.
For each question, `--dense-top-k 10` adds up to ten chunks with file paths
to the prompt and stores them in `extra.context`. The engine reloads
the saved vectors on restart.

[`agentB dense+ tools`](configs/agentB%20dense%2B%20tools.sh) uses `plain`,
`dense`, and `bm25`. As in `dense bm25 rerank`, Dense and BM25
each select 30 chunks. RRF merges the lists and sends up to 30 candidates
to `Qwen3-Reranker-0.6B`. The agent gets the top ten chunks with file
paths before the mandatory first Bash call. Results are saved in
`extra.context`.

[`agentB dense+ tools bm25`](configs/agentB%20dense%2B%20tools%20bm25.sh) adds
`--bm25-search`. At any step, the agent can choose Bash or call
`search(query="swamp mummy rare drops", top_k=5)`. Search uses the whole
BM25 index without embeddings or reranking. `passages` returns chunks
with `file` paths relative to `/corpus` and `bm25_score` values.
`top_k` accepts 1 through 10 and defaults to 5. Calls count toward the
shared tool limit and are saved in `extra.steps` when debugging is enabled.

In both combined configs, every model call, including the final answer,
is limited to 4096 completion tokens (`--max-completion-tokens 4096`).

To run the combined agent with local Qwen4 FP8, select
`agentB dense+ thinking bm25` and `Qwen 4 35B`.

For Qwen3.5-9B through OpenRouter, set `OPENROUTER_KEY` and use
`runs/all_experiments.sh 'agentB' 'Qwen 3.5 9B' bl_tiny`.
This mode requires neither a GPU nor `MODELS_DIR`. If needed, set
`OPENROUTER_PROXY` before `run_rest_api` for the engine's HTTPS requests.
For the judge, the setting is read when sourcing `runs/serve_judge.sh`.
Use `--answer-timeout 2400` in `infer`.

For DeepSeek V4.1 Flash 1017, use `DeepSeek 4.1 Flash` with
`agentB` or `agentB llms`. Use the same OpenRouter settings as for
Qwen. Kimi K3 writes the guide by default in the variant that uses one.

To add a variant, create a file in `configs/` following
[`agentB dense tools roc.sh`](configs/agentB%20dense%20tools%20roc.sh).
The preset supplies `INFERENCE_LLM`. The first argument to `run_agent_api`
selects the local serving mode (`thinking` or `tools`). Bash is available by default. `--tools` takes a comma-separated
list of tools. `--dense-top-k N` enables the embedding model,
`--guide-dir /llms` loads the guide, and `--guide-dir /roc --roc` adds
the guide and summaries. Other flags are passed to the server.
[`run.sh`](run.sh) registers the models and selects the containers.

## Corpus guide

To compare with `agentB`, run `agentB llms` with the same preset.
After writing the documents while building `llms`,
`moonshotai/kimi-k3` through OpenRouter receives the task,
`agent_description.txt`, the `/corpus/docs` path, and access to Bash.
The model chooses which files to read regardless of corpus size. Set
`AGENT_GUIDE_MODEL` to choose another model and `AGENT_GUIDE_STEPS` to
limit steps (defaults to 32, with up to 96 commands). Commands and usage
are saved to `work/llms.debug.json`. If a draft exceeds 9000 characters
including spaces, the model gets one chance to shorten it. Indexing fails
if the revision still exceeds the limit. Qwen receives `index/llms.txt`
with each question, including after a restart. The plain config makes
no LLM calls during indexing.

## Reasoning over Corpus (ROC)

Start the [`agentB dense tools roc` config](configs/agentB%20dense%20tools%20roc.sh)
with `runs/all_experiments.sh 'agentB dense tools roc' 'Qwen 3.6 35B'`. Prepare
`plain`, `dense`, and `roc` first. Building `roc` requires
`OPENROUTER_KEY`.

After preparing the guide, the same model (`AGENT_GUIDE_MODEL`, which
defaults to `moonshotai/kimi-k3`) runs 20 sequential Bash sessions.
`AGENT_ROC_ITERATIONS` sets the number of sessions, and
`AGENT_GUIDE_STEPS` limits the steps in each. A step can include several
commands. Each session begins a new conversation and receives a task to
cross-reference sources for questions that lexical or vector search
struggles to answer.

A separate container without network access gets a writable copy of
`docs/`. The model reads `docs/_llms.txt`, keeps notes in
`docs/autosummary_todo.txt`, and creates or edits
`docs/autosummary_*.txt`. These names are reserved in the original corpus
root. Traces with commands and usage are saved by session number starting
at `work/roc/01.json`.

After the last session, the engine deletes both temporary files, moves only
the finished summaries to `index/docs/` and `catalog.jsonl`, and clears the
working copy. Indexing fails if there are no summaries. Summaries are marked
`metadata.generated_by=roc`. Only original documents are embedded. The agent
uses Bash in `/corpus/roc` to read summaries. The document count in the API
response and the corpus fingerprint describe the source dataset.
`roc_documents` in the manifest records the number of summaries.
For each question, the agent receives the guide from `index/llms.txt` and
a reminder to look for summaries and verify them against sources.

### Using agents in other engines

The shared [agent_sandbox](../../natural_rag/agent_sandbox) runs commands
and manages the model conversation. The engine defines the tasks, prepares
the input, and checks the results for the [guide](components/indexing/guide.py) and
[ROC](components/indexing/roc.py).

1. Add the `COPY --from=agent_sandbox` line from the [Dockerfile](Dockerfile)
   to your Dockerfile alongside the standard HTTP server. The command
   `bash runs/runner/build.sh shared` builds both images from HEAD. Use
   the target engine's name for a different engine.
2. In the launch function, set `local SANDBOXES=read`, `write`, or
   `read,write` between `prepare_rest_api` and `start_engine`. The choice
   determines which directories are available for the server's lifetime.
   Both containers allow Bash by default. Set `SANDBOX_TOOLS` for the read
   container and `SANDBOX_WRITE_TOOLS` for the write container to override
   the tool lists. Pass the corresponding list to the model through
   `options.tools` (defaults to `["bash"]`).
3. Create `Agents(options)` at server startup with `openai_base_url` and
   `llm_model`. Register `agents.close` for shutdown cleanup as shown in
   [serve.py](serve.py). Call sessions sequentially.

```python
from natural_rag.agent_sandbox import Agents

agents = Agents(options)
try:
    result = agents.run(sandbox="read", system=system_prompt, prompt=question,
                        max_steps=16, max_calls=24)
finally:
    agents.close()
```

Each `run` call starts a new conversation and clears `/tmp`. The `model`
argument can override the default. The answer is returned in
`result["answer"]`, and the default trace is in `result["extra"]`. For
`sandbox="write"`, the server prepares input files in `agents.workspace`
and validates the results before importing them into the index. Working
files persist between sessions until the containers stop.

## Index and answers

`POST /v1/index` accepts an empty `params` object. When the health
response advertises `accepts_text_path`, the CLI sends the source path
relative to `docs/` in `metadata.text_path`, including its extension
and revision suffix. Clients that omit the path get numeric file names.
The engine writes the received `text` as-is in UTF-8. `catalog.jsonl`
stores `file`, `id`, `title`, and `metadata`. Agents open the existing
`plain` index. The guide and vectors are mounted in separate directories.

`POST /v1/answer` supports `params.max_steps` (minimum 2) and
`params.debug` (defaults to `true`). The `extra` field in
`answers/<i>.json` stores calls, results, timing, the model, and usage
if the provider returns it. Set the limits `AGENT_MAX_STEPS=16` and
`AGENT_MAX_CALLS=24` before `run_rest_api`. The last step is reserved
for the final answer. Consider the model's context size when choosing
limits. Each command gets 10 seconds and 16 KiB of combined stdout and
stderr. The engine stops the command if it exceeds a limit. Each call
starts a fresh shell. Files in `/tmp` persist between steps of one question.

## Isolation

The server uses `SHARED_IMAGE` (defaults to `natural-rag-shared`) with
writable access to `/work` and read-only access to shared indexes.
The [launch script](../../runs/sandbox.sh) creates separate containers
from `SANDBOX_IMAGE` (defaults to `natural-rag-sandbox`). Each has a Unix
socket to the server and a `/corpus` directory. For `read`, that directory
is a read-only index. For `write`, it is a temporary directory that the
server sees as `/workspace`. Guide generation and answering use `read`,
and ROC uses `write`. The sandbox has networking disabled and receives
neither credentials nor the Docker socket. Scratch files use a 64 MiB
tmpfs. Docker runs with limits of 512 MiB, 64 processes, and one CPU's
worth of quota when CFS is available. The process is also pinned to one
core. If the sandbox is lost, restart the containers with `stop_rest_api`
and `run_rest_api`.

## ROCsub

[`roc+`](configs/roc%2B.sh) builds a standalone index from the dataset
documents and needs no existing indexes. Kimi K3 needs `OPENROUTER_KEY`,
and the subagents use the local vLLM preset `Qwen3.6-35B-A3B-BF16-tools`.
To test one session with real models, run the following command.

```bash
AGENT_ROC_ITERATIONS=1 runs/all_experiments.sh roc+ 'Qwen 3.6 35B' bl_tiny
```

By default, Kimi runs eight sessions of 64 steps each
(`AGENT_ROC_ITERATIONS` and `AGENT_GUIDE_STEPS`). The first session starts
without a generated guide. At the beginning of each session, the prompt
asks Kimi to read or create `/workspace/README.md`. The engine checks
for `README.md` after every session and for `llms.txt` after the last.
For each missing file, the engine makes one request to Kimi with the
finished session history, outside the step budget. The response is saved
as returned, without validation or retries. The prompt asks Kimi to create
`autosummary_*` files directly in `final/` without subdirectories and
link to them with paths like `docs/autosummary_topic.md`. For `llms.txt`,
the target is 5500 characters and the maximum is 9000 including spaces.
These are prompt limits, and the engine saves the text as returned.

In the workspace, Kimi saves the plan, hypotheses about questions,
materials for subagents, and results. Both models use Bash from
`/corpus` and have read-only access to the corpus. Only Kimi can write
to `/workspace`.

- `search(query, top_k=5)` searches the source documents and all regular
  UTF-8 files in the workspace. A shared SQLite FTS5 BM25 index stays in
  memory during the build. Chunks contain 512 tokens with an overlap of 64.
  Before each search the engine checks the workspace for changes, removes
  stale chunks, and indexes new or changed files. Symbolic links are skipped.
- `run_subagents(tasks)` is available only to Kimi. A separate Qwen session
  with a fresh history is started for each of the 1–10 tasks. Tasks run
  sequentially on one model. Each session aims for 20 nonempty Qwen
  responses. If a session ends early, Kimi receives one reminder. The
  build continues even if a session has fewer than 20 responses. Traces
  are stored in `work/rocsub/NN/`.

The index includes `index/llms.txt`, used for each question at inference
time, and the contents of `/workspace/final/` copied into `index/docs/`
with the `index/catalog.jsonl` catalog. Final files must be nonempty UTF-8
text. There is no file size limit. The rest of the workspace is temporary
and is removed when the containers stop.

### Session statistics

At the end of each `roc` or `roc+` session, the engine logs a line
with duration, Kimi input and output tokens, Bash call count, and file
changes. The `created`, `modified`, and `deleted` counters compare
paths and metadata in the workspace at the start and end of the session.
For `roc+`, the log also shows changes in `final/`, the number of
Qwen tasks, the share of nonempty responses, time spent waiting for
subagents, subagent token counts, and the number of BM25 queries. Kimi's
token counts include additional requests to create `README.md` and
`llms.txt`. Missing usage or a missing task trace leaves the total
incomplete and marked `missing`.

- `opened_docs` shows the share of original documents that Linux inotify
  observed being opened. An open event alone cannot establish that the
  model read the whole file. Queue overflow is reported as `partial`
  and unavailable monitoring as `unavailable`.
- `bm25_docs` shows the number of distinct original documents in the BM25
  results before tool responses are truncated. Both counters combine Kimi
  and Qwen activity and reset at the start of each session.

### Hybrid corpus search with ROCsub

`agentB dense+ roc+ thinking bm25` needs an existing `roc+` index
for the same dataset. During the build, the engine takes the original
documents from the dataset and copies all final ROCsub documents directly
into `docs/`. For example, `final/topic/limits.md` becomes
`docs/autosummary_limits.md`. If names collide, a number is added after
the prefix. The original path of each final file is stored in
`metadata.rocsub_path` in `catalog.jsonl`, and the original source
document paths are preserved.

The vector index and BM25 use the same chunks from the combined corpus.
The `llms.txt` guide is stored separately and passed with each question
before the reranked results. Bash and the `search` tool operate on the
same corpus. Once built, the config's own index suffices for inference.

```bash
runs/all_experiments.sh 'agentB dense+ roc+ thinking bm25' 'Qwen 3.6 35B' bl_tiny
```
