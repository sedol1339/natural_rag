# Source this script again for each dataset, preset and config.
OUTPUT_DIR=generated/${DATASET_NAME:?Set the dataset}/${MODEL_PRESET:?Load a model preset}/${CONFIG_NAME:?Source the engine config}
WORK_DIR=${work_dir_override:-$OUTPUT_DIR/work}
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/evals

use_own_index() {
  PRIVATE_INDEX_COPY=0
  INDEX_MODE=own
  INDEX_DIR=$OUTPUT_DIR/index
  INDEX_MOUNTS=()
  declare -gA INDEX_SOURCES=()
}

prepare_index_path() {
  local pair name dst dir tmp selection owner engine
  local -a selected=()
  local -A seen=()
  local -a pairs=("${USE_INDEX[@]}") names=()
  use_own_index
  if [[ -L ${OUTPUT_DIR%/*} || -L $OUTPUT_DIR ]]; then
    echo "Unsafe result path: $OUTPUT_DIR" >&2
    return 1
  fi
  selection=$(command python -m runs.runner.indexes "$DATASET_NAME" "$MODEL_PRESET" "$CONFIG_NAME") || return
  read -r engine selection <<< "$selection"
  if [[ $selection != - ]]; then IFS=, read -ra selected <<< "$selection"; fi
  if [[ ${selected[0]:-} == */"$CONFIG_NAME" ]]; then
    # Reuse a completed build of this same config from another preset.
    pairs=("$CONFIG_NAME:/index")
    INDEX_MODE=shared
    if [[ $engine != shared ]]; then PRIVATE_INDEX_COPY=1; fi
  elif [[ -v REPLACE_INDEX ]]; then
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
  if (( ${#selected[@]} != ${#pairs[@]} )); then
    echo "Unexpected index owners for $CONFIG_NAME" >&2
    return 1
  fi
  for pair in "${pairs[@]}"; do
    name=${pair%%:*}
    dst=${pair#*:}
    owner=${selected[${#names[@]}]}
    if [[ ! $name =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.+-]*(\ +[a-zA-Z0-9_.+-]+)*$ || ${owner#*/} != "$name" || $owner == "$MODEL_PRESET/$CONFIG_NAME" ||
          ! $dst =~ ^(/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)+$ || $dst == /work ||
          ( $INDEX_MODE == replace && $dst/ == /output/* ) ||
          -n ${INDEX_SOURCES[$dst]:-} || -n ${seen[$owner]:-} ]]; then
      echo "Invalid USE_INDEX: $pair" >&2
      return 1
    fi
    dir=generated/$DATASET_NAME/$owner/index
    if [[ -L ${dir%/*/*} || -L $dir || -L ${dir%/*} || ! -f $dir/.done ||
          ( ! -f $dir/manifest.json && ! -f $dir/index/manifest.json ) ]]; then
      echo "No completed index at $dir" >&2
      return 1
    fi
    dir=$(realpath -- "$dir") || return
    seen[$owner]=1
    names+=("$owner")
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
