# Baseline without a corpus

`nocorpus` sends the description from `agent_description.txt` as the system
message if the file exists, and the question as the user
message. The model answers without documents or tools. For cloud models, the request omits
`tools` and explicitly disables the [OpenRouter web plugin](https://openrouter.ai/docs/guides/features/plugins/overview).
The preset supplies the inference model. The same 8,192-token output limit
applies to local and cloud models. This example uses `Sol 6.2`.

The `index` stage saves a manifest with the agent description and corpus
fingerprint for the standard check in `infer`. It skips storing and indexing
documents. The `index` response returns `count: 0`.

If OpenRouter finishes generation with `stop` or `length` and returns
empty text, the report shows the response separately and awards zero points
when a rubric or reference answer is available. API errors still abort
inference.

## Running the baseline

Run these commands from the repository root on a machine that can reach
OpenRouter. You need Docker, the project environment, and an API key in
`OPENROUTER_KEY`. The following smoke test uses one question.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag \
  -t natural-rag-nocorpus engines/nocorpus
source runs/common.sh
DATASET_NAME=bl_tiny
config=engines/nocorpus/configs/nocorpus.sh
source "$config"
load_model_preset 'Sol 6.2' "$config"
source runs/set_paths.sh
run_rest_api
python -m natural_rag index --dataset "$DATASET_NAME"
python -m natural_rag infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" \
  --answer-timeout 300 --limit-questions 1
stop_rest_api
```

For indexing and inference, run `runs/all_experiments.sh nocorpus 'Sol 6.2'`.

## Dataset baselines

Build the image as above or use the runner. With the project environment
active, these commands stop after inference.

```bash
runs/all_experiments.sh oracle 'Qwen 3.6 35B' bl_medium
runs/all_experiments.sh oracle_docs 'Qwen 3.6 35B' bl
runs/all_experiments.sh reference_answer None bl_medium
```

All four configurations keep the standard manifest and skip retrieval. The
server advertises its `--answer-input` in `GET /v1/health` as `answer_input`.
The CLI checks it against the explicit `infer --answer-input` before sending
any annotations. Each mode requires exactly its own additional field on
`POST /v1/answer`. Plain `nocorpus` accepts neither. Rubrics stay on the client.

- `oracle` uses `--answer-input context`. For example,
  `"context": [{"doc_id": "Page", "text": "An excerpt."}]`.
  The CLI resolves every locator in `relevant` using the dashboard matching
  rules, merges overlapping spans in document order, and uses the entire
  document for an omitted or empty `loc`. An unmatched locator stops
  inference before generation. The user message starts with
  `Possibly relevant:`, followed by document IDs, passages and the question.
  An empty list leaves the question unchanged. No reference answer is sent.
- `oracle_ND` uses the same passages and prompt as `oracle`, with
  `--no-agent-description` for indexing, inference and evaluation.
  It creates its own manifest without `agent_description.txt`.
- `oracle_docs` uses `infer --answer-input documents` with the same server
  mode and REST field as `oracle` (`context`). It sends each document in
  `relevant` once, in first occurrence order, including pages without
  locators. Only document IDs are needed for selection. The prompt format
  and empty-context behavior are unchanged. The local context window
  defaults to 98,304 tokens including up to 8,192 output tokens.
  Override it with `LLM_CONTEXT_SIZE` if needed.
- `reference_answer` uses `--answer-input reference_answer`. For example,
  `"reference_answer": "An answer."`. The engine returns this string
  unchanged without loading a model or needing a model API key.
  The CLI selects the first non-empty answer, skips questions without
  references or rubrics and fails if a graded question lacks a reference.
  Evaluation is a separate stage and still uses a judge.

## BL question router

The `bl question router` config uses the `Qwen 3.5 4B` preset. Submit it with
`"infer_only": true` and no judge. The request sends one fixed zero-shot
instruction and the question, with temperature 0, seed 0, thinking disabled and
up to 12 output tokens. After trimming outer whitespace, a stopped completion
must equal `DENSE_DOCS` or `AGENT_G`. Invalid, empty or timed-out completions use
`DENSE_DOCS` with the reason recorded. Route decisions live in `answers/*.json`
under `extra.route` and `extra.route_fallback`.

From the repo root, compare with the paired Qwen 4 BL Dense Docs and Agent G
archives that already have Haiku 5.5 verdicts:

```bash
python -m prepare_dataset.bl_router 'generated/bl/Qwen 3.5 4B/bl question router/answers'
```

Quality uses the same question-normalized rubric score as the dashboard. The
seeded random baseline samples exactly the same number of Agent G choices on
the paired judged questions. Request wall time covers the router call alone.
