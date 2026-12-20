#!/usr/bin/env bash
# Копируется через SSH до git fetch. Запускается в отдельной user unit.
set -euo pipefail
export RUNNER_STATE=${0%/*}
exec >>"$RUNNER_STATE/log" 2>&1
trap 'rc=$?; echo "Код завершения $rc"; echo "$rc" > "$RUNNER_STATE/exit.tmp"; mv "$RUNNER_STATE/exit.tmp" "$RUNNER_STATE/exit"' EXIT
cd "$HOME/workdir/natural_rag"
commit=$1 engine=$2 config=$3 dataset=$4 replace=$5 base=$6 manifest=$7
phase=$8 token=$9
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 GIT_TERMINAL_PROMPT=0
unset http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY

stage() {
    echo "=== $1 ==="
    echo "$1" > "$RUNNER_STATE/stage.tmp"
    mv "$RUNNER_STATE/stage.tmp" "$RUNNER_STATE/stage"
}

if [[ $phase == continue ]]; then stage infer; else stage deploy; fi
[[ $(git branch --show-current) == oleg ]] || { echo 'Нужна ветка oleg'; exit 1; }
git diff --quiet HEAD -- || { echo 'В облачном репозитории есть изменения'; exit 1; }
if [[ $phase != continue ]]; then
    git fetch origin oleg
    git merge-base --is-ancestor "$commit" FETCH_HEAD
    git merge --ff-only "$commit"
    uv sync --locked --inexact
fi
[[ $(git rev-parse HEAD) == "$commit" ]] || { echo 'На A100 другой коммит'; exit 1; }
echo "HEAD $commit"
source .venv/bin/activate
export MODELS_DIR=/mnt/rag-data/models VLLM_BIN="$HOME/.local/bin/vllm"
if [[ -f $HOME/.config/natural-rag/openrouter.env ]]; then
    source "$HOME/.config/natural-rag/openrouter.env"
fi
# Маршрут задаётся при регистрации OpenRouter, локальные HTTP-запросы идут напрямую.
export OPENROUTER_PROXY=${OPENROUTER_PROXY:-http://127.0.0.1:17890}
if [[ $phase != continue ]]; then
    systemctl --user restart natural-rag-models@8100.service
    stage build
    bash runs/runner/build.sh "$engine"
    stage clean
fi
root=generated/$dataset
out=$root/$config
complete() {
    [[ -f $1/index/.done && -f $1/answers/.done ]]
}
[[ -f engines/$engine/configs/$config.sh && -f datasets/$dataset/questions.yaml ]]
if [[ $base != - ]]; then
    complete "$root/$base" || { echo "Нет готового $base"; exit 1; }
    echo "$manifest  $root/$base/index/manifest.json" | sha256sum -c -
fi
if [[ -L $out || ( -e $out && ! -d $out ) ]]; then
    echo "Небезопасный путь $out"; exit 1
fi
prepare_output() {
    if complete "$out" && [[ $replace != 1 ]]; then
        echo "На A100 уже есть готовый $config. Подтвердите перезапуск."; exit 1
    fi
    saved=$root/.runner-incoming/$token
    if [[ $phase == infer ]]; then
        if [[ $base == - ]]; then
            [[ -f $saved/index/.done && ! -L $saved/index ]] || { echo "Не получен индекс с VPS"; exit 1; }
        else
            [[ $(readlink "$saved/index") == "../$base/index" ]] || { echo "Ошибка ссылки на индекс"; exit 1; }
        fi
    fi
    if [[ -d $out ]]; then
        echo "Удаляю $out"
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
    # Вторая служба использует тот же индекс на A100, без очистки и загрузки.
    [[ $(cat "$out/.runner-id") == "$token" && -f $out/index/.done ]] || {
        echo "Не найден индекс текущего запуска"; exit 1
    }
else
    prepare_output
fi
if [[ $phase == index ]]; then
    RUNNER_INDEX_ONLY=1 bash runs/all_experiments.sh "$config" "$dataset"
    test -f "$out/index/.done"
else
    RUNNER_START_AT=infer bash runs/all_experiments.sh "$config" "$dataset"
    complete "$out"
fi
du -sb "$out" | cut -f1 > "$RUNNER_STATE/bytes"
