#!/usr/bin/env bash
# Run from the repository root with the project environment activated.
set -euo pipefail
relevant=0
for arg in "$@"; do
  case "$arg" in
    --relevant) relevant=1 ;;
    --dry-run|-h|--help) exec python -m prepare_dataset.bl_analysis "$@" ;;
  esac
done

: "${OPENROUTER_KEY:?Export OPENROUTER_KEY first}"
export LLM_PROXY_PORT=${BL_ANALYSIS_PORT:-8112}
source runs/common.sh
OUTPUT_DIR=generated/bl_analysis
mkdir -p "$OUTPUT_DIR"
exec 9>"$OUTPUT_DIR/.lock"
flock -n 9 || { echo "BL analysis is already running" >&2; exit 1; }

config="agentB roc"
if (( relevant )); then
  OUTPUT_DIR+=/relevant
  config=plain
fi
selection=$(python -m runs.runner.indexes bl "Astra 6.3" "$config")
IFS=, read -r plain roc <<< "${selection#* }"
if [[ $plain == - ]]; then plain="Astra 6.3/plain"; fi
index_dir=$(realpath "generated/bl/$plain/index")
declare -A INDEX_SOURCES=()
indexes=("$index_dir")
if (( ! relevant )); then
  INDEX_SOURCES[/roc]=$(realpath "generated/bl/$roc/index")
  indexes+=("${INDEX_SOURCES[/roc]}")
fi
for dir in "${indexes[@]}"; do
  test -f "$dir/.done" && test -d "$dir/docs" || { echo "Incomplete index: $dir" >&2; exit 1; }
done
test -s "$index_dir/catalog.jsonl"
security=$(docker info --format '{{json .SecurityOptions}}')
docker_user_args=()
if [[ $security != *name=rootless* ]]; then
  docker_user_args=(--user "$(id -u):$(id -g)")
fi
runtime_dir=$(mktemp -d /tmp/bl-analysis.XXXXXXXX)
engine_container=${runtime_dir##*/}
aux_containers=()
engine_docker_args=()
cleanup() {
  if (( ${#aux_containers[@]} )); then docker rm -f "${aux_containers[@]}" >/dev/null; fi
  rm -rf -- "$runtime_dir"
  if [[ ${registered:-} ]]; then stop_models; fi
}
trap cleanup EXIT
start_sandbox read bash "$index_dir" ,readonly
# Do not pass the run lock to a persistent proxy daemon.
serve_models openrouter openai/gpt-6.3-astra 9>&-
registered=1
export SANDBOXES=read BL_ANALYSIS_SOCKET="$runtime_dir/read-ipc/agent.sock"
python -m prepare_dataset.bl_analysis "$@"
