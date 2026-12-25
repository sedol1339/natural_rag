#!/usr/bin/env bash
# Reuse indexes built before shared retrieval using their original engine layout.
set -euo pipefail
batch=$1
legacy=$2
original=$HOME/workdir/natural_rag
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export MODELS_DIR=/mnt/rag-data/models VLLM_BIN="$HOME/.local/bin/vllm"
source "$original/.venv/bin/activate"
if [[ -f $HOME/.config/natural-rag/openrouter.env ]]; then
    source "$HOME/.config/natural-rag/openrouter.env"
fi
export OPENROUTER_PROXY=${OPENROUTER_PROXY:-http://127.0.0.1:17890}
export RUNNER_START_AT=infer

run_pipeline() {
    DATASET_NAME=$1
    local config=$2 engine
    shift 2
    cd "$legacy"
    local -a configs=(engines/*/configs/"$config.sh")
    [[ ${#configs[@]} == 1 && -f ${configs[0]} ]]
    engine=${configs[0]#engines/}
    engine=${engine%%/*}
    bash runs/runner/build.sh "$engine"
    systemctl --user restart natural-rag-models@8100.service
    source runs/common.sh
    source "${configs[0]}"
    source runs/set_paths.sh
    [[ -f $INDEX_DIR/.done ]]
    run_rest_api
    local answers
    answers=$(realpath -m "$ANSWERS_DIR")
    # The current checkout contains both the updated questions and selection CLI.
    (
        cd "$batch/code"
        python -m natural_rag infer --dataset "$DATASET_NAME" \
            "${DENSE_DATASET_ARGS[@]}" "${AGENT_DATASET_ARGS[@]}" \
            --answers "$answers" --answer-timeout 2400 --question-indices "$@"
    )
    stop_rest_api
}

while IFS=$'\t' read -r origin dataset engine config indices; do
    [[ -n $origin ]] || continue
    echo "=== $(date -Is) $origin/$dataset/$config legacy questions $indices ==="
    set +e
    (set -e; run_pipeline "$dataset" "$config" $indices) < /dev/null
    rc=$?
    set -e
    printf '%s\t%s\t%s\t%s\n' "$origin" "$dataset" "$config" "$rc" >> "$batch/status.tsv"
    echo "=== $dataset/$config exit $rc ==="
done < "$batch/legacy-plan.tsv"
