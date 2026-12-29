# Shared indexes

The `natural-rag-shared` image runs [Dense](dense.md), [BM25](bm25.md),
[agents](agent.md) and LongContext.

## Code layout

- [serve.py](serve.py) selects the HTTP adapter in [components/](components/).
  Dense and BM25 share [request and response helpers](components/passages_api.py).
- [indexing/](components/indexing/) builds agent indexes and generates guides
  and summaries. [augment.py](components/indexing/augment.py) merges saved
  ROC or ROCsub outputs with the original documents.
- [retrieval/](components/retrieval/) owns catalog I/O, chunking, search,
  reranking and passage-based generation. LightRAG and NanoGraphRAG copy this
  directory into their images. Keep its imports independent of the other
  shared engine components and the agent sandbox.
- [rest_api_rag](../../natural_rag/rest_api_rag/) handles HTTP, server startup
  and index locks. [agent_sandbox](../../natural_rag/agent_sandbox/) manages
  tool sessions and their CLI options.

## Tests

From the repository root, activate the project environment, build from HEAD
and run the [Docker smoke test](../../tests/shared/docker_smoke.py) with
stub models on `bl_tiny`. The test uses a temporary run directory.

```bash
source .venv/bin/activate
bash runs/runner/build.sh shared
.venv/bin/python tests/shared/docker_smoke.py
```

Run the shared engine tests from the repository root with the engine's
Python environment. The integration tests use local HTTP servers with stub models.

```bash
uv sync --locked --project engines/shared
PYTHONPATH=.:engines/shared engines/shared/.venv/bin/python -m unittest discover -s tests/shared
PYTHONPATH=.:engines/shared engines/shared/.venv/bin/python -m unittest discover -s tests/integration -p test_dense_api.py
```

## Indexes and inference

| Config | Index contents | Inference |
|---|---|---|
| plain | Original UTF-8 files in docs/ and catalog.jsonl | Indexing only |
| bm25 | passages.sqlite3 with FTS5 over chunks | BM25 |
| dense 128, dense 256, dense, dense 1024 | Chunks and vectors for the specified window size (512 tokens for `dense`) | Dense |
| dense roc rerank | Chunks and vectors for original documents and ROC summaries | Dense and reranking |
| dense bm25 roc rerank | Chunks, vectors, and FTS5 for original documents and ROC summaries | Dense + BM25, reranking, top 10 |
| dense bm25 roc rerank top30 | Chunks, vectors, and FTS5 for original documents and ROC summaries | Dense + BM25, reranking, top 30 |
| llms | llms.txt | Indexing only |
| roc | llms.txt, docs/autosummary_*.txt, and a summary catalog | Indexing only |
| [roc+](agent.md#rocsub) | llms.txt and final documents from Kimi K3 with local Qwen subagents | Indexing only |

All indexes also contain a manifest and a completion marker. Dense stores
its manifest at `index/index/manifest.json`, and the others use
`index/manifest.json`. Both `llms` and `roc` require `OPENROUTER_KEY` and
build the guide independently. Inference reuses the saved guide without
model calls to prepare it.

`longcontext post` and `longcontext pre` use the existing
`plain` and `llms` indexes. Select `Qwen 4 35B` for
[local Qwen4 FP8](../../AGENTS.md#qwen4-fp8-and-ttft) with thinking disabled. In `post`, the question follows the corpus, so
vLLM can reuse the whole shared prefix. In `pre`, the question also
appears before the corpus, so the corpus must be processed again whenever
the question changes. The `longcontext post thinking` and
`longcontext pre thinking` variants keep the corresponding block
order and enable `reasoning_effort=high`.

The local LongContext variants use `plain` without a generated guide. All
place the question last, so the shared corpus prefix can be cached.

| Config | Prefix | Question-specific evidence |
|---|---|---|
| `longcontext plain thinking` | Full documents | None |
| `longcontext prose thinking` | Markdown prose paragraphs | None |
| `longcontext prose 128 thinking` | First 128 cl100k tokens of prose per document | None |
| `longcontext prose bm25 thinking` | Markdown prose paragraphs | Five original BM25 passages |

Use `--document-view prose` to skip Markdown blocks that look like headings,
lists, quotes, code or tables. This heuristic can lose facts, especially in
infoboxes and recipes. Titles remain in the prefix even for empty extracts.
`--document-tokens` limits the body of each document using the indexing
tokenizer. It does not impose a total input limit on the generator.
`--bm25-dir /bm25 --bm25-top-k 5` appends unfiltered passages from a
compatible BM25 index and records them in `extra.context`. If needed,
include `--guide-dir /llms` and mount the matching guide. All options are
applied at server startup and keep the original indexes unchanged.

## Example

First build any missing indexes for the same dataset. Run the following in
the project environment with the models configured. For the first two
configs, `RUNNER_INDEX_ONLY=1` skips answer generation.

```bash
RUNNER_INDEX_ONLY=1 runs/all_experiments.sh 'dense' 'Qwen 3.6 35B' bl_tiny
RUNNER_INDEX_ONLY=1 runs/all_experiments.sh bm25 'Qwen 3.6 35B' bl_tiny
runs/all_experiments.sh llms 'Qwen 3.6 35B' bl_tiny
runs/all_experiments.sh 'dense bm25 rerank llms' 'Qwen 3.6 35B' bl_tiny
```

The [last config](configs/dense%20bm25%20rerank%20llms.sh) defines
`USE_INDEX=('dense:/index' bm25:/bm25 llms:/llms)`. Each pair specifies
the owner's name and an absolute container path. List each direct owner
once on a single line. The runner checks that each index is ready and
mounts the directories read-only. The three resolved owners are saved in declaration
order, one `preset/config` per line, in
`generated/bl_tiny/Qwen 3.6 35B/dense bm25 rerank llms/use_index.txt`. Logs and
timings stay with the owners. Answers record all index IDs in `answers/run.json`.

`bm25 rerank` uses `bm25`. The reranking and ND variants of `dense` without ROC use
`dense` and mount `bm25` and `llms` as indicated by their names.
ND variants omit the dataset description from the answer prompt and keep
the same guide. Agents use `plain`, and Dense variants also mount
`dense`. Variants with a guide read `llms`, and the ROC variant gets
the guide and summaries from `roc`. For these agents, vectors cover the
original documents only.

`bm25 roc+` and `dense roc+` use the existing
`agentB dense+ roc+ thinking bm25` index over the original documents
and ROCsub reference material. The first selects up to ten fragments by
BM25 score, and the second by vector similarity. Both pass the fragments
directly to the model, without reranking or `llms.txt`.

## Building an index from existing indexes

[`dense roc rerank`](configs/dense%20roc%20rerank.sh) sets the
following variables.

```bash
USE_INDEX=(plain:/index roc:/roc)
REPLACE_INDEX=1
```

Prepare `plain` and `roc` on the same dataset. If both already exist,
run only the last command. Building `roc` uses OpenRouter.

```bash
runs/all_experiments.sh plain 'Qwen 3.6 35B' bl_tiny
runs/all_experiments.sh roc 'Qwen 3.6 35B' bl_tiny
runs/all_experiments.sh 'dense roc rerank' 'Qwen 3.6 35B' bl_tiny
```

The runner mounts source indexes read-only during the build. The container
reserves `/output` for the config's own `index/`. The config passes
source paths to the engine only when `INDEX_MODE=replace`. Before
inference, the runner opens a new container with the finished index at
`/index`. It skips creating `use_index.txt`. Source indexes remain with
their owners. See [Dense](dense.md) and the
[runner README](../../runs/runner/README.md) for details.

Older runs with symbolic links remain available in the dashboard. When
rerunning through the queue, check the list of dependent results before
replacing the index. On a manual run, the source list cannot overwrite
the directory containing the previous standalone index.
