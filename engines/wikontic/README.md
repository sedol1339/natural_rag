# Wikontic

Wikidata-aligned GraphRAG with the `wikontic_pipeline.py` adapter, Qdrant
prefixes in `wikontic_prefix.py`, coverage checks in `graph_health.py`,
and the HTTP server in `serve.py`.

Run all commands from the repository root.

## HTTP service

The service implements the shared Natural RAG HTTP contract. The manifest
is stored in `--index-dir`, and triplets and aliases are stored in a
separate persistent Qdrant instance. A new index gets a
`wikontic_<index_id>` namespace. Keep the manifest directory and Qdrant
storage across restarts. The service checks the prefix, graph coverage,
and vector settings, loads Contriever, and returns the previous ID.
A new `POST /v1/index` clears the local directory and builds an index in
a new namespace. The previous collections remain in Qdrant.

If the build is interrupted, keep `manifest.json.tmp` and Qdrant storage.
Repeat `index` with the same corpus and parameters, adding `"resume":true`
to the original `--params` JSON. Wikontic resumes in the existing namespace
and skips documents whose triplets were saved. Pages containing only the
standard redirect stub remain in the corpus but are excluded from the
coverage check. The server adapter is in
[`engines/wikontic/serve.py`](serve.py).

### Running in Docker

Prepare an `.env` file with `OPENAI_API_KEY`, `OPENAI_BASE_URL`,
`LLM_MODEL` for triplet extraction, and `ANSWER_MODEL` for answers.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag -t natural-rag-wikontic engines/wikontic
docker network create natural-rag-wikontic
docker volume create wikontic_qdrant
docker run -d --name wikontic-qdrant --network natural-rag-wikontic \
  -v wikontic_qdrant:/qdrant/storage qdrant/qdrant:v1.18.3
mkdir -p generated/wikontic-http-index
docker run --rm --name wikontic-api --network natural-rag-wikontic \
  --env-file .env -e WIKONTIC_QDRANT_URL=http://wikontic-qdrant:6333 \
  -v "$PWD/generated/wikontic-http-index:/index" -p 127.0.0.1:8080:8080 \
  natural-rag-wikontic
```

The image pins Python 3.12, CPU-only PyTorch, and the `facebook/contriever`
revision. For `mode=structured`, prepare the shared ontology in the same
Qdrant instance before indexing. See [Shared ontology](#shared-ontology)
for the setup steps.

To authenticate with Qdrant, add `WIKONTIC_QDRANT_API_KEY` to `.env`.

### Running with local Qwen3.6-35B-A3B

The config uses `Qwen3.6-35B-A3B` for triplet extraction and answers.
The `facebook/contriever` model from the Docker image computes embeddings.
`run_rest_api` starts Qdrant in Docker with storage under
`$INDEX_DIR/qdrant_storage/`. For `bl_medium`, this resolves to
`generated/bl_medium/Qwen3.6_35B_preset/wikontic/index/qdrant_storage/`. `stop_rest_api`
stops the container. To move a run, stop it and copy the entire `index/`
directory, including the manifest and `qdrant_storage/`. Restarting with
the same directory opens the existing index for `infer`. To continue an
interrupted build, add `"resume":true` to `--params`.

For an existing external Qdrant instance, set `WIKONTIC_QDRANT_URL` and,
if needed, `WIKONTIC_QDRANT_API_KEY`. If only the manifest remains from an
older run and the previous database is gone, move the old `index/` out of
the way and run `index` again. To run indexing and inference, use
`runs/all_experiments.sh wikontic Qwen3.6_35B_preset`.

```bash
export MODELS_DIR=/mnt/rag-data/models
source runs/common.sh
DATASET_NAME=bl_tiny
config=engines/wikontic/configs/wikontic.sh
source "$config"
load_model_preset Qwen3.6_35B_preset "$config"
source runs/set_paths.sh
run_rest_api
```

To index Russian-language material, pass `--params '{"language":"ru"}'`
to `index`. After the run, call `stop_rest_api`.

### Parallel normalization during indexing

The `wikontic.sh` config uses `WIKONTIC_BATCH_SIZE=8` as a starting point
for the A100 80 GB. It sets the batch size in triplets and the limit on
concurrent model requests (`--max-num-seqs` in vLLM). To restore sequential
processing, set `WIKONTIC_BATCH_SIZE=1` before starting
`runs/all_experiments.sh wikontic Qwen3.6_35B_preset`. Use separate result directories to
compare settings, since an existing index retains the graph already built.

In `dynamic` mode, documents are processed one at a time. In each batch,
subject and object names are refined in parallel first, then relation
names. Each LLM call receives a separate prompt. Candidate search and alias
writes are single-threaded. At each stage, candidates are selected before
the new aliases for that stage are written, so the resulting graph can
differ from the sequential build. In `structured` mode the batch size
is always 1.

When running the server directly, `--batch-size` defaults to 1.
`POST /v1/index` can override it through `params.batch_size` (an integer
of at least 1). The vLLM concurrency limit stays the same. On `resume`,
the server restores the batch size from the manifest, defaults to 1 for
older indexes, and rejects batch size changes.

### API usage

`POST /v1/index` accepts `mode` (defaults to `dynamic`), `language`
(`en` or `ru`), and `normalize_llm_replies` (enabled by default). The
optional request field `agent_description` is saved in the manifest and
added to system prompts for entity search, question decomposition, and
answer generation. In dynamic mode, normalization also retries extraction
on shorter fragments if the original triplet response cannot be parsed.

`POST /v1/answer` accepts `hop_depth` (defaults to 1), `use_qualifiers`,
`use_filtered_triplets`, `qa_collapsing`, and `debug`. The response
includes available triplets as text. With `debug=true`, the client saves
them together with available document IDs and timing in `extra.debug` in
`answers/<i>.json`.

```bash
client=(python -m natural_rag)
data=(--dataset-path datasets/bl_tiny)
answers=generated/wikontic-http-run/bl_tiny/answers
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}" --params '{"mode":"dynamic","language":"ru"}'
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --startup-timeout 120 \
  --params '{"hop_depth":1}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/wikontic-http-run/bl_tiny/evals
```

Check `curl -fsS http://127.0.0.1:8080/v1/health`. Expect `empty` before
the build, and `ready` with the same ID after building and restarting with
the same volume.

For saved bundles, see [Qdrant diagnostics](analysis/README.md). To keep
earlier answers, set a new `--answers-dir` in `infer`.

### Shared ontology

For `structured`, prepare the ontology once in the same persistent Qdrant
instance. The example uses `WIKONTIC_QDRANT_URL` to reach Qdrant from the
Python environment.

```bash
PYTHONPATH=. engines/wikontic/.venv/bin/python engines/wikontic/extensions/setup_ontology.py \
  --backend qdrant --qdrant-url "$WIKONTIC_QDRANT_URL" --language ru

python -m natural_rag index --dataset-path datasets/bl_tiny \
  --url http://127.0.0.1:8080 --params '{"mode":"structured","language":"ru"}'
```

### Backup and migration

To back up one collection, select its physical name from the Qdrant
response. Set `COLLECTION`, then get `SNAPSHOT` from the POST response.

```bash
curl -fsS "$WIKONTIC_QDRANT_URL/collections"
url="$WIKONTIC_QDRANT_URL/collections/${COLLECTION:?Set COLLECTION}"
curl -fsS -X POST "$url/snapshots"
curl -fsS "$url/snapshots/${SNAPSHOT:?Set the snapshot name}" -o "$SNAPSHOT"
```

Set the new instance's address as `TARGET_URL` and restore the collection.

```bash
curl -fsS -X POST -F "snapshot=@$SNAPSHOT" \
  "${TARGET_URL:?Set the new Qdrant URL}/collections/$COLLECTION/snapshots/upload?wait=true"
```

To copy the whole graph, stop Qdrant, back up its volume, and restore it
into a new empty volume. Use only one Qdrant process per storage directory.

```bash
docker stop qdrant
docker run --rm -v qdrant_storage:/source:ro alpine tar czf - -C /source . > qdrant_backup.tar.gz
docker start qdrant
docker volume create qdrant_restored
docker run --rm -i -v qdrant_restored:/target alpine tar xzf - -C /target < qdrant_backup.tar.gz
```

Keep the HTTP manifest directory too. If you have only an old Qdrant store,
build the HTTP index from the dataset in a new manifest directory.
