#!/usr/bin/env bash
# Copied over SSH before git fetch and run in a separate user unit.
set -euo pipefail
export RUNNER_STATE=${0%/*}
exec >>"$RUNNER_STATE/log" 2>&1
trap 'rc=$?; echo "Exit code $rc"; echo "$rc" > "$RUNNER_STATE/exit.tmp"; mv "$RUNNER_STATE/exit.tmp" "$RUNNER_STATE/exit"' EXIT
cd "$HOME/workdir/natural_rag"
commit=$1 engine=$2 config=$3 dataset=$4 confirmed=$5 base=$6 inputs=$7 manifest=$8
phase=$9 token=${10} branch=${11:-oleg}
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 GIT_TERMINAL_PROMPT=0
unset http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY

stage() {
    echo "=== $1 ==="
    echo "$1" > "$RUNNER_STATE/stage.tmp"
    mv "$RUNNER_STATE/stage.tmp" "$RUNNER_STATE/stage"
}

if [[ $phase == continue ]]; then stage infer; else stage deploy; fi
[[ -n $branch && $branch != -* ]] || { echo 'Invalid deployment branch'; exit 1; }
ref=refs/heads/$branch
git check-ref-format "$ref"
git diff --quiet HEAD -- || { echo 'The cloud checkout has uncommitted changes'; exit 1; }
if [[ $phase != continue ]]; then
    git fetch origin "$ref"
    git merge-base --is-ancestor "$commit" FETCH_HEAD || {
        echo "Selected commit $commit is absent from origin/$branch"; exit 1;
    }
    if git show-ref --verify --quiet "$ref"; then
        git merge-base --is-ancestor "$ref" "$commit" || {
            echo "The A100 branch $branch cannot fast-forward to selected commit $commit"; exit 1;
        }
        if [[ $(git branch --show-current) != "$branch" ]]; then git switch "$branch"; fi
        git merge --ff-only "$commit"
    else
        git switch --create "$branch" "$commit"
    fi
    uv sync --locked --inexact
fi
[[ $(git branch --show-current) == "$branch" ]] || { echo "The A100 checkout is on a different branch"; exit 1; }
[[ $(git rev-parse HEAD) == "$commit" ]] || { echo 'The A100 checkout is on a different commit'; exit 1; }
echo "HEAD $commit"
source .venv/bin/activate
export MODELS_DIR=/mnt/rag-data/models VLLM_BIN="$HOME/.local/bin/vllm"
if [[ -f $HOME/.config/natural-rag/openrouter.env ]]; then
    source "$HOME/.config/natural-rag/openrouter.env"
fi
# OpenRouter registration configures the route. Local HTTP requests connect directly.
export OPENROUTER_PROXY=${OPENROUTER_PROXY:-http://127.0.0.1:17890}
unset RUNNER_WARM_REVISION RUNNER_WARM_TOKEN LLM_PROXY_WARM_ACTIVE
if [[ $phase == infer && $engine == shared && $inputs != - && ${config%/*} == "Qwen 4 35B" &&
      -f $HOME/.config/natural-rag/warm-qwen4-dense ]] &&
      rg -qx 'WARM_QWEN4_DENSE=1' "engines/$engine/configs/${config#*/}.sh"; then
    export RUNNER_WARM_REVISION=$commit RUNNER_WARM_TOKEN=$token
fi
if [[ $phase != continue ]]; then
    if [[ -z ${RUNNER_WARM_REVISION:-} ]]; then
        systemctl --user restart natural-rag-models@8100.service
    fi
    stage build
    bash runs/runner/build.sh "$engine"
    stage clean
fi
preset=${config%/*}
name=${config#*/}
python -c 'import sys; from natural_rag.index_sources import RUN_ID; sys.exit(0 if RUN_ID.fullmatch(sys.argv[1]) else "Invalid run ID")' "$config"
root=generated/$dataset
[[ ! -L $root/$preset ]]
mkdir -p "$root/$preset"
export RUNNER_INPUTS=$inputs
out=$root/$config
index_ready() {
    if [[ $base == - ]]; then
        [[ -f $1/index/.done && ! -L $1/index && ! -e $1/use_index.txt && ! -L $1/use_index.txt ]]
    else
        [[ -f $1/use_index.txt && $(paste -sd, "$1/use_index.txt") == "$base" ]]
    fi
}
complete() {
    index_ready "$1" && [[ -f $1/answers/.done ]]
}
[[ -f engines/$engine/configs/$name.sh && -f datasets/$dataset/questions.yaml ]]
verify_input() {
    local dir=$1 file=$1/manifest.json
    [[ -f $dir/.done && ! -L $dir ]] || { echo "No completed result at $dir"; exit 1; }
    if [[ ! -f $file ]]; then file=$dir/index/manifest.json; fi
    echo "$2  $file" | sha256sum -c -
}
if [[ $inputs != - ]]; then
    IFS=, read -ra sources <<< "$inputs"
    IFS=, read -ra hashes <<< "$manifest"
    incoming=$root/.runner-incoming/$token-inputs
    for i in "${!sources[@]}"; do
        owner=$root/${sources[i]}
        staged=$incoming/${sources[i]}/index
        [[ ! -L $owner && ! -L ${owner%/*} ]] || { echo "Unsafe path $owner"; exit 1; }
        if [[ $phase != continue && -d $staged ]]; then
            verify_input "$staged" "${hashes[i]}"
            mkdir -p "$owner"
            # Publish under ya.lock, preserving the owner's other artifacts.
            previous=$staged.previous
            if [[ -e $owner/index || -L $owner/index ]]; then
                mv -T -- "$owner/index" "$previous"
            fi
            if ! mv -T -- "$staged" "$owner/index"; then
                if [[ -e $previous || -L $previous ]]; then mv -T -- "$previous" "$owner/index"; fi
                exit 1
            fi
            rm -rf -- "$previous"
            rmdir "${staged%/*}"
            rmdir --ignore-fail-on-non-empty "${staged%/*/*}"
        fi
        verify_input "$owner/index" "${hashes[i]}"
    done
    if [[ -d $incoming ]]; then rmdir "$incoming"; fi
fi
if [[ -L $out || ( -e $out && ! -d $out ) ]]; then
    echo "Unsafe path $out"; exit 1
fi
prepare_output() {
    if [[ $confirmed != 1 ]] && { [[ -f $out/answers/.done ]] ||
        { [[ -f $out/index/.done ]] && grep -qx INDEX_ONLY=1 "engines/$engine/configs/$name.sh"; }; }; then
        echo "A completed result for $config already exists on the A100. Confirm the rerun."; exit 1
    fi
    saved=$root/.runner-incoming/$token
    if [[ $phase == infer ]]; then
        index_ready "$saved" || { echo "The index was not received from the VPS"; exit 1; }
    fi
    if [[ -d $out ]]; then
        echo "Removing $out"
        rm -rf -- "$out"
    fi
    if [[ $phase == infer ]]; then
        mv -T -- "$saved" "$out"
    else
        mkdir -p "$out"
    fi
    echo "$token" > "$out/.runner-id"
}

if [[ $phase == continue ]]; then
    # The second service reuses the same index on the A100 without clearing or uploading it.
    [[ $(cat "$out/.runner-id") == "$token" ]] && index_ready "$out" || {
        echo "The index for the current run was not found"; exit 1
    }
else
    prepare_output
fi
if [[ $phase == index ]]; then
    RUNNER_INDEX_ONLY=1 bash runs/all_experiments.sh "$name" "$preset" "$dataset"
    index_ready "$out"
else
    RUNNER_START_AT=infer bash runs/all_experiments.sh "$name" "$preset" "$dataset"
    complete "$out"
fi
du -sb "$out" | cut -f1 > "$RUNNER_STATE/bytes"
