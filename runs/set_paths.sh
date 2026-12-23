# Source this script again for each dataset and config pair.
OUTPUT_DIR=generated/${DATASET_NAME:?Set the dataset}/${CONFIG_NAME:?Source the engine config}
WORK_DIR=${work_dir_override:-$OUTPUT_DIR/work}
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/evals

use_own_index() {
  INDEX_MODE=own
  INDEX_DIR=$OUTPUT_DIR/index
  INDEX_MOUNTS=()
  declare -gA INDEX_SOURCES=()
}

prepare_index_path() {
  local pair name dst dir tmp
  local -a pairs=("${USE_INDEX[@]}") names=()
  use_own_index
  if [[ -v REPLACE_INDEX ]]; then
    if [[ $REPLACE_INDEX != 1 || ${#pairs[@]} == 0 ]]; then
      unset USE_INDEX REPLACE_INDEX
      echo "Set REPLACE_INDEX=1 together with a non-empty USE_INDEX" >&2
      return 1
    fi
    if [[ ${RUNNER_START_AT:-index} != infer ]]; then INDEX_MODE=replace; fi
  elif (( ${#pairs[@]} )); then
    INDEX_MODE=shared
  fi
  unset USE_INDEX REPLACE_INDEX
  if [[ $INDEX_MODE != shared ]]; then
    if [[ -L $INDEX_DIR || -e $OUTPUT_DIR/use_index.txt || -L $OUTPUT_DIR/use_index.txt ]]; then
      echo "Index at $OUTPUT_DIR belongs to another config" >&2
      return 1
    fi
    if [[ $INDEX_MODE == own ]]; then return 0; fi
  fi
  for pair in "${pairs[@]}"; do
    name=${pair%%:*}
    dst=${pair#*:}
    if [[ ! $name =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ || $name == "$CONFIG_NAME" ||
          ! $dst =~ ^(/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)+$ || $dst == /work ||
          ( $INDEX_MODE == replace && $dst/ == /output/* ) ||
          -n ${INDEX_SOURCES[$dst]:-} || " ${names[*]} " == *" $name "* ]]; then
      echo "Invalid USE_INDEX: $pair" >&2
      return 1
    fi
    dir=generated/$DATASET_NAME/$name/index
    if [[ -L $dir || -L ${dir%/*} || ! -f $dir/.done ||
          ( ! -f $dir/manifest.json && ! -f $dir/index/manifest.json ) ]]; then
      echo "No completed index at $dir" >&2
      return 1
    fi
    dir=$(realpath -- "$dir") || return
    names+=("$name")
    INDEX_SOURCES[$dst]=$dir
    INDEX_MOUNTS+=(--mount "type=bind,\"src=${dir//\"/\"\"}\",dst=$dst,readonly")
  done
  # The current config owns the built index even when it uses other indexes as inputs.
  if [[ $INDEX_MODE == replace ]]; then return 0; fi
  INDEX_DIR=${INDEX_SOURCES[/index]:-${INDEX_SOURCES[${pairs[0]#*:}]}}
  mkdir -p -- "$OUTPUT_DIR" || return
  if [[ -e $OUTPUT_DIR/index && ! -L $OUTPUT_DIR/index ]]; then
    echo "A config-owned index already exists at $OUTPUT_DIR" >&2
    return 1
  fi
  tmp=$(mktemp "$OUTPUT_DIR/.sources.XXXXXX") || return
  printf '%s\n' "${names[@]}" > "$tmp" || return
  mv -T -- "$tmp" "$OUTPUT_DIR/use_index.txt" || return
  for name in index requests/index index_timing.json index.log; do
    if [[ -L $OUTPUT_DIR/$name && ! -L $OUTPUT_DIR/requests ]]; then
      unlink "$OUTPUT_DIR/$name" || return
    fi
  done
}

prepare_index_path
