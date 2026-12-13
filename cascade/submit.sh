#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Использование: bash cascade/submit.sh NAME [опции sbatch] -- команда [аргументы...]' >&2
    exit 2
}

[[ -n ${1:-} && $1 != -* && $1 != */* ]] || usage
name=$1
shift
options=()
while (( $# )) && [[ $1 != -- ]]; do
    options+=("$1")
    shift
done
# Нужны и разделитель, и команда.
(( $# >= 2 )) || usage
shift
[[ -n $1 ]] || usage

# SLURM_SUBMIT_DIR и рабочий каталог задания должны указывать на один checkout.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs
exec sbatch "${options[@]}" \
    --job-name="$name" --chdir="$PWD" \
    --output="$PWD/logs/%x-%j.log" --error="$PWD/logs/%x-%j.err" \
    "$PWD/cascade/job.sh" "$@"
