#!/usr/bin/env bash
set -euo pipefail

dataset=${DATASET_PATH:-datasets/bl_tiny}
run=${OUTPUT_DIR:-generated/light-01}
port=${LIGHTRAG_PORT:-8080}
env_file=${LIGHTRAG_ENV_FILE:-.env.lightrag}
params='{"query_mode":"hybrid"}'
dataset_name=$(python -c 'from natural_rag_evals.run_layout import dataset_name_from_path; import sys; print(dataset_name_from_path(sys.argv[1]))' "$dataset")
index="$run/$dataset_name/index"
mkdir -p "$index"

cid=$(docker run --rm -d --env-file "$env_file" -p "127.0.0.1:$port:8080" \
      --mount "type=bind,src=$(realpath "$index"),dst=/index" natural-rag-lightrag)
trap 'docker stop "$cid" >/dev/null' EXIT

client=(python -m natural_rag_evals)
data=(--dataset-path "$dataset" --output-dir "$run")
api=(--url "http://127.0.0.1:$port")

"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --params "${LIGHTRAG_QUERY_PARAMS:-$params}"

docker stop "$cid" >/dev/null
trap - EXIT
"${client[@]}" evaluate "${data[@]}" --no-judge
