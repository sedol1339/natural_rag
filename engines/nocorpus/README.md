# Baseline without a corpus

`nocorpus` sends the description from `agent_description.txt` as the system
message if the file exists, and the question as the user
message. The model answers without documents or tools. For cloud models, the request omits
`tools` and explicitly disables the [OpenRouter web plugin](https://openrouter.ai/docs/guides/features/plugins/overview).
The preset supplies the inference model. The same 8,192-token output limit
applies to local and cloud models. This example uses `Sol6.2_preset`.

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
load_model_preset Sol6.2_preset "$config"
source runs/set_paths.sh
run_rest_api
python -m natural_rag index --dataset "$DATASET_NAME"
python -m natural_rag infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" \
  --answer-timeout 300 --limit-questions 1
stop_rest_api
```

For indexing and inference, run `runs/all_experiments.sh nocorpus Sol6.2_preset`.
