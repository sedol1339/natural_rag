#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
    echo 'Не задана команда для задания Slurm' >&2
    exit 2
fi

exec "$@"
