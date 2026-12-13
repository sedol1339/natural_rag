#!/usr/bin/env bash

# Старые задания с собственными #SBATCH подключают эти функции через source.
cascade_environment() {
    export HOME="/userspace/${SLURM_JOB_USER:-$(id -un)}"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export DO_NOT_TRACK=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1
    # FlashInfer требует JIT-компиляции через nvcc, на узлах CUDA 11 нужен torch.
    export VLLM_USE_FLASHINFER_SAMPLER=0
    if [[ -d /usr/local/cuda-11/bin ]] && ! command -v nvcc >/dev/null; then
        export PATH="/usr/local/cuda-11/bin:$PATH"
    fi
}

cascade_cache() {
    local root=$1
    export PIP_CACHE_DIR="$root/pip" HF_HOME="$root/huggingface"
    export TORCH_HOME="$root/torch_cache" XDG_CACHE_HOME="$root/xdg_cache"
    export TRITON_CACHE_DIR="$root/triton_cache"
    export VLLM_CACHE_ROOT="$root/vllm_cache" VLLM_CACHE_DIR="$root/vllm_cache"
    export FLASHINFER_WORKSPACE_DIR="$root/flashinfer_workspace"
}

# У старых CLI и GraphRAG-Bench зависимости привязаны к окружению фазы.
cascade_activate() {
    local env_dir="$HOME/.conda/envs/$1"
    source "$HOME/miniconda3/etc/profile.d/conda.sh" || return 1
    conda activate "$env_dir" || return 1
    phase_python="$env_dir/bin/python"
    [[ -x "$phase_python" ]] || { echo "Нет Python в $env_dir" >&2; return 1; }
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    return 0
fi

set -euo pipefail
if (( $# == 0 )); then
    echo 'Не задана команда для задания Slurm' >&2
    exit 2
fi

cascade_environment
export PROJECT_ROOT="$PWD"
export CLIENT_PYTHON="$PROJECT_ROOT/.venv/bin/python"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$HOME/cache/tiktoken}"
cascade_cache "$HOME/cache/cascade"
exec "$@"
