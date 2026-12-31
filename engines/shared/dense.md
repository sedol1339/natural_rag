# Dense RAG

Graph-free QA baseline. The engine splits source text into windows of 512
`cl100k_base` tokens with an overlap of 64, prepends the title to the text
for embedding, and sends chunks in batches of 32. At query time, NumPy
computes exact cosine similarity with each chunk. By default, the generator
receives the top ten fragments and indexing uses no generative LLM.

## Model settings

By default, both models use the OpenAI API and `OPENAI_API_KEY`. The
embedding model is `text-embedding-3-small`, and the generator is
`gpt-4o-mini`.

### Local models

See the [Dense config](configs/dense.sh) and the
[experiment script](../../runs/all_experiments.sh) to run with vLLM and
enable MTP for the LLM.

If a separate OpenAI-compatible server hosts Qwen3-Embedding on port 8002,
set `EMBED_BASE_URL=http://127.0.0.1:8002/v1`, `EMBED_API_KEY=local`, and
`EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B`. Use a separate index directory.
To compare with GraphRAG, keep `OPENAI_API_KEY` and the shared
`gpt-4o-mini` generator.

For a fully local run, also set `OPENAI_BASE_URL` (for example
`http://127.0.0.1:11434/v1` for Ollama), `OPENAI_API_KEY` (`local` works
for Ollama), and `ANSWER_MODEL` to the installed model name. For
Qwen3-Embedding, the engine automatically prepends an instruction to the
query. Override it with `EMBED_QUERY_PREFIX`. Use an empty string if
the server adds the prefix itself.

### Running an experiment

The [`dense rerank` config](configs/dense%20rerank.sh) starts
Qwen3-Reranker-0.6B through vLLM on port 8004. Put the weights in
`$MODELS_DIR/Qwen3-Reranker-0.6B`.

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3-Reranker-0.6B \
  --local-dir "$MODELS_DIR/Qwen3-Reranker-0.6B"
```

Run `runs/all_experiments.sh 'dense rerank' 'Qwen 3.6 35B'` to start. When running the
server directly, use `--rerank-model` to name a model on the same proxy
as the generator. Dense selects 30 candidates by cosine similarity, sends
them to `/v1/rerank` in batches of up to four pairs, and passes the top ten
to the generator. The request's `top_k` overrides the final chunk count.
When `top_k > 30`, the candidate pool expands to `top_k`. The proxy logs
reranker requests in the inference logs. `extra.context` stores the
original cosine score and `rerank_score`. Reranking uses the existing Dense
index with the same indexing settings.

The [`dense roc rerank` config](configs/dense%20roc%20rerank.sh)
builds one index over original documents from `plain` and summaries from
`roc`. For the build, pass `--plain-dir /index --roc-dir /roc --index-dir /output`
to the server together. Dense checks the manifests against the dataset and
reads documents from the two `catalog.jsonl` files. The engine excludes
`llms.txt` from the index and prompt. The reranker receives candidates
from the combined search. Summary IDs in `extra.context` have the `roc:` prefix.

In `index/index/manifest.json`, `index_sources` stores the IDs of both
input indexes, and `roc_documents` stores the number of summaries.
`corpus_fingerprint` describes the original dataset, while
`indexed_corpus_fingerprint` includes the documents and summaries. The
resulting index is self-contained for inference. See the
[shared index instructions](README.md) for launch commands.

The [`bm25 128` config](configs/bm25%20128.sh) builds a CPU BM25 index
with the same 128-token windows and 64-token overlap as `dense 128`.
[`dense 128 thinking bm25 15+5`](configs/dense%20128%20thinking%20bm25%2015%2B5.sh)
mounts both indexes and keeps the first 15 dense hits, then appends up to
five BM25 hits that are new by chunk row. Further ranked dense hits fill
any remaining slots. The configured `--bm25-supplement` reserves up to five
slots when the request overrides `top_k` and always reserves at least one
slot for the dense prefix. Lexical additions have a `bm25_score` in
`extra.context`. The usual passage formatter preserves the selected order
in the answer prompt.

The [`dense 128 thinking top20 merged` config](configs/dense%20128%20thinking%20top20%20merged.sh)
uses the same ranked hits as `dense 128 thinking top20`. With
`--merge-overlap-from /plain`, startup verifies the original corpus and
reconstructs the saved chunks' character offsets. The answer prompt
combines selected spans from the same document when they overlap or
touch. A merged passage takes the position of its highest-ranked hit.
`extra.context` lists the original chunks and their scores.

The [`dense 128 thinking top20 merged blocks` config](configs/dense%20128%20thinking%20top20%20merged%20blocks.sh)
adds `--merge-markdown-blocks`. The server maps original CommonMark
blocks at startup. In rank order it tries to complete any block cut by a
merged passage boundary. The serialized user prompt must fit within the
original raw passages' budget, estimated using `cl100k_base`.

The [`dense 128 thinking top20 merged fill` config](configs/dense%20128%20thinking%20top20%20merged%20fill.sh)
uses `--merge-fill-candidates 12` to try the next 12 dense hits in rank
order. It keeps whole ranges that add source text and fit within the raw
top 20 user prompt's serialized `cl100k_base` budget. `extra.context`
includes the original hits and the additional accepted hits.

The [`dense 128 thinking top20 merged docs` config](configs/dense%20128%20thinking%20top20%20merged%20docs.sh)
tries complete original documents in order of their best hit. It replaces
each document's selected spans when the serialized user prompt fits within
`--merge-doc-max-tokens 6500` using `cl100k_base`. If the merged prompt
already exceeds the cap, the engine keeps all selected evidence and logs
the overflow. `extra.context` lists the original chunks and scores.

The [`dense 128 thinking top20 merged fill6500` config](configs/dense%20128%20thinking%20top20%20merged%20fill6500.sh)
uses the same ranked fill with `--merge-fill-max-tokens 6500` and tries
up to 44 more hits from the same search. If the merged top 20 alone
exceeds the cap, the engine keeps those passages and logs the overflow.

The [`dense 128 thinking top20 merged sections` config](configs/dense%20128%20thinking%20top20%20merged%20sections.sh)
adds `--merge-doc-sections-first`. The engine tries the source section
containing each ranked hit's start and any later section headings crossed
by that hit. A section extends to the next CommonMark heading of equal
or higher level. Whole-document expansion uses any remaining budget.

The [`dense bm25 rerank` config](configs/dense%20bm25%20rerank.sh)
enables `--bm25-dir /bm25`. Dense and BM25 each select up to 30 candidates
from the same chunks. The server combines their results with Reciprocal
Rank Fusion, summing `1 / (60 + rank)` across lists with ranks starting at
one, and passes the top 30 candidates to the reranker. For `top_k > 30`,
the limits rise to `top_k`. In `extra.context`, `score` is the RRF score,
and `dense_score` and `bm25_score` are present for the respective lists
that returned the chunk. The server opens the existing SQLite database
from `bm25` read-only and checks that its corpus, tokenizer, window size,
and overlap match `dense`. After preparing both indexes, run
`runs/all_experiments.sh 'dense bm25 rerank' 'Qwen 3.6 35B'`.

The [`dense bm25 rerank top30` config](configs/dense%20bm25%20rerank%20top30.sh)
sets `--rerank-candidates 100 --top-k 30`. Dense and BM25 each return up
to 100 chunks. After RRF, the reranker scores up to 100 of the best
chunks and passes the top 30 to the LLM. A request's explicit `top_k`
takes precedence over `--top-k`. Run
`runs/all_experiments.sh 'dense bm25 rerank top30' 'Qwen 3.6 35B'` to start.

The [`dense bm25 roc rerank`](configs/dense%20bm25%20roc%20rerank.sh) and
[`dense bm25 roc rerank top30`](configs/dense%20bm25%20roc%20rerank%20top30.sh)
configs apply the search and reranking settings of their non-ROC
counterparts to source documents and summaries from `plain` and `roc`.
`--build-bm25` writes `passages.sqlite3` alongside the Dense vectors and
manifest using the same chunks. The resulting index is self-contained for
inference. After preparing `plain` and `roc`, run
`runs/all_experiments.sh 'dense bm25 roc rerank' 'Qwen 3.6 35B'` or
`runs/all_experiments.sh 'dense bm25 roc rerank top30' 'Qwen 3.6 35B'`.

The [`dense bm25 rerank llms` config](configs/dense%20bm25%20rerank%20llms.sh)
loads a [prepared guide](README.md) from `llms/index/llms.txt`. Qwen receives
it before the reranked chunks in context. The search settings match those
in `dense bm25 rerank`.

For a standalone Dense server with its own index, run these commands
from the repository root.

```bash
data=(--dataset-path datasets/bl_tiny)
api=(--url http://127.0.0.1:8080)
python -m natural_rag index "${data[@]}" "${api[@]}"
python -m natural_rag infer "${data[@]}" "${api[@]}" \
  --answers 'generated/bl_tiny/Qwen 3.6 35B/dense/answers' --params '{"top_k":10}'
```

`GET /v1/health` reports the index state. After the build, the directory
contains normalized `float32` vectors, chunk text with source document
IDs, and a manifest. Restarting with the same directory loads the vectors
without recomputing embeddings. Use a new index directory if the embedding
model, endpoint, query prefix, or chunking settings change. `--chunk-size`
and `--chunk-overlap` set the source text window in tokens before adding
the title for embedding. If an interrupted build left an `index.tmp`,
repeat the build in a new empty directory.

`POST /v1/index` accepts `params: {}` and optional `agent_description`.
The engine saves the description in the index and adds it to the system
prompt when generating answers. `POST /v1/answer` accepts `top_k` and
`debug`. `extra.context` returns the retrieved fragments, their titles,
document IDs, and cosine scores. With `debug=true`,
`extra.debug.answer_seconds` contains the server processing time.
