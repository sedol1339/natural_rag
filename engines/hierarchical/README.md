# Hierarchical

Graph-free, tree-structured RAG.

## Running an experiment

The [`hierarchical`](configs/hierarchical.sh) config launches a local
`Qwen3.6-35B-A3B` model through vLLM to build the tree and generate answers.
The `gte-multilingual-base` model computes embeddings through vLLM, as in
the dense baseline. Run `runs/all_experiments.sh hierarchical Qwen3.6_35B_preset` to start.

## HTTP server

The image pins Python 3.12 and a Linux x86_64 CPU environment. The models
are available over OpenAI-compatible APIs. Set `OPENAI_BASE_URL` and
`OPENAI_API_KEY` for the model API in `.env.hierarchical`, then run these
commands from the repository root.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag -t natural-rag-hierarchical engines/hierarchical
index="$PWD/generated/hierarchical-http/bl_tiny/index"
mkdir -p "$index"
docker run --rm --env-file .env.hierarchical -p 127.0.0.1:8080:8080 \
  -v "$index:/index" natural-rag-hierarchical
```

The server accepts `OPENAI_BASE_URL` and `OPENAI_API_KEY`, `LLM_MODEL` for
building the tree (defaults to `Qwen3.6-35B-A3B`), `ANSWER_MODEL` for
answers (defaults to `Qwen3.6-35B-A3B`), and `MAX_COMPLETION_TOKENS`
for both calls (defaults to 16384). The tree-building model must support
structured output using JSON Schema. For embeddings, set `EMBED_MODEL`
(defaults to `gte-multilingual-base`), `EMBED_BASE_URL` (defaults to
`OPENAI_BASE_URL`), and `EMBED_API_KEY` (uses `OPENAI_API_KEY` when the URL
is shared).

In another terminal, check the index state. Expect `state=ready` after
the build.

```bash
curl -fsS http://127.0.0.1:8080/v1/health
```

Then run the client.

```bash
data=(--dataset-path datasets/bl_tiny)
answers=generated/hierarchical-http/bl_tiny/answers
api=(--url http://127.0.0.1:8080)
python -m natural_rag index "${data[@]}" "${api[@]}"
python -m natural_rag infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params '{"top_k":15}'
python -m natural_rag evaluate "${data[@]}" --base-url https://api.openai.com/v1 \
  --answers-dir "$answers" --out generated/hierarchical-http/bl_tiny/evals
```

Send an empty parameters object to `POST /v1/index`. The engine saves the
optional `agent_description` from the request in the index and adds it to
the system prompt when generating the answer. `POST /v1/answer` accepts a
positive integer `top_k` (defaults to 15) and optional `debug`. The client
saves the context with tree entries and match scores. With `debug=true`,
the same entries, scores, and timing are also written to `extra.debug` in
`answers/<i>.json`. On restart with the same directory, the server reads
`index.json`, keeps the ID, and recomputes the entry embeddings. If you have
only `entries.pkl`, rebuild the index from the dataset using
`natural_rag index`. During indexing, the server saves a tree snapshot after
processing each document as `index/dump_stages/step_NNNN.txt`, with adjacent
`step_NNNN.log` files. Numbering starts at zero. The server clears the
directory before rebuilding the index.
The server adapter is in [`engines/hierarchical/serve.py`](serve.py).

## Context selection during inference

1. Each entry has separate embeddings for its name (`name`), summary
   (`summary`), full text (`text`), and each keyword from `keywords`.
   The `parent` field defines its position in the tree.
2. The engine compares the question embedding with every vector using
   cosine similarity. An entry's score is the highest similarity across its
   fields. The engine selects up to `top_k` unique entries by score, with
   no similarity threshold.
3. For the first 15 entries, the engine adds every ancestor up to the root.
   Each node counts once. The synthetic `<root>` is excluded from the count.
4. The engine fills the remaining slots up to 30 using the same ranking.
   Eligible entries are the direct children of nodes selected in step 3
   that have yet to be selected. This includes children of ancestors and all
   top-level entries (children of `<root>`). Children of nodes added in this
   step are ineligible.

An explicit `top_k` replaces 15 and 30 with `top_k` and `2 × top_k`.
For example, if the 15 matches add six ancestors, nine slots remain for
children. If fewer candidates are available, the engine takes them all.
If step 3 already produced 30 entries or more, the engine keeps every
path intact and skips step 4.

The model receives the question and the tree. Each node heading contains
`name` and `summary`, as in `dump_stages/step_NNNN.txt`. During inference
the full `text` also appears below the heading. A sample tree excerpt
follows.

```text
<root>
└── Museums: City museums
    The city has two museums.
    ├── (1 more child entries not shown)
    └── Planetarium: Opening hours
        The planetarium is open daily from 10:00 to 18:00.
```

`extra.matches` stores matches from both selection stages with their scores,
excluding entries added solely as ancestors. `extra.context` stores the
full entries for all nodes in tree traversal order.
