#!/usr/bin/env bash
# Run selected questions against staged indexes; each pipeline is isolated.
set -euo pipefail
batch=$1
original=$HOME/workdir/natural_rag
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export MODELS_DIR=/mnt/rag-data/models VLLM_BIN="$HOME/.local/bin/vllm"
source "$original/.venv/bin/activate"
export PYTHONPATH=$PWD
if [[ -f $HOME/.config/natural-rag/openrouter.env ]]; then
    source "$HOME/.config/natural-rag/openrouter.env"
fi
export OPENROUTER_PROXY=${OPENROUTER_PROXY:-http://127.0.0.1:17890}
export RUNNER_START_AT=infer
run_pipeline() {
    DATASET_NAME=$1
    local engine=$2 config=${3#*/} preset=${3%/*}
    shift 3
    bash runs/runner/build.sh "$engine"
    # Configurations can register the same model with different parameters.
    systemctl --user restart natural-rag-models@8100.service
    source runs/common.sh
    source "engines/$engine/configs/$config.sh"
    load_model_preset "$preset" "engines/$engine/configs/$config.sh"
    source runs/set_paths.sh
    [[ ${INDEX_ONLY:-0} != 1 && -f $INDEX_DIR/.done ]]
    run_rest_api infer
    local timeout=2400
    if [[ $engine == nocorpus ]]; then timeout=300; fi
    python -m natural_rag infer --dataset "$DATASET_NAME" \
        "${DENSE_DATASET_ARGS[@]}" "${AGENT_DATASET_ARGS[@]}" \
        --answers "$ANSWERS_DIR" --answer-timeout "$timeout" "${INFER_ARGS[@]}" --question-indices "$@"
    stop_rest_api
}

plan=${2:-$batch/plan.tsv}
while IFS=$'\t' read -r origin dataset engine config indices; do
    [[ -n $origin ]] || continue
    echo "=== $(date -Is) $origin/$dataset/$config questions $indices ==="
    ln -sfn "$batch/$origin" generated
    # A separate shell preserves errexit and allows the parent to continue after failure.
    set +e
    (set -e; run_pipeline "$dataset" "$engine" "$config" $indices) < /dev/null
    rc=$?
    set -e
    printf '%s\t%s\t%s\t%s\n' "$origin" "$dataset" "$config" "$rc" >> "$batch/status.tsv"
    echo "=== $dataset/$config exit $rc ==="
done < "$plan"
python -m natural_rag.serve_models.control models/stop || true
