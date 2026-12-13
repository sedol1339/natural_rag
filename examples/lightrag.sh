#!/usr/bin/env bash
set -euo pipefail

dataset=${DATASET_PATH:?Укажите каталог датасета}
index=${INDEX_DIR:?Укажите каталог индекса}
answers=${ANSWERS_DIR:?Укажите каталог ответов}
port=${LIGHTRAG_PORT:-8080}
env_file=${LIGHTRAG_ENV_FILE:-.env.lightrag}
params='{"query_mode":"hybrid"}'
mkdir -p "$index"

cid=$(docker run --rm -d --env-file "$env_file" -p "127.0.0.1:$port:8080" \
      --mount "type=bind,src=$(realpath "$index"),dst=/index" natural-rag-lightrag)
trap 'docker stop "$cid" >/dev/null' EXIT

client=(python -m natural_rag_evals)
data=(--dataset-path "$dataset")
api=(--url "http://127.0.0.1:$port")

"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params "${LIGHTRAG_QUERY_PARAMS:-$params}"

docker stop "$cid" >/dev/null
trap - EXIT
