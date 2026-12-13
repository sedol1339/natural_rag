#!/usr/bin/env bash
set -euo pipefail

client=(python -m natural_rag_evals)
data=(--dataset-path tests/fixtures/demo --output-dir "${OUTPUT_DIR:-generated/demo-01}")
api=(--url "${DEMO_URL:-http://127.0.0.1:8080}")

"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}"
"${client[@]}" evaluate "${data[@]}" --no-judge
