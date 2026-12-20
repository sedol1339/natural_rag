# Подключать заново для каждой пары датасета и конфигурации.
OUTPUT_DIR=generated/${DATASET_NAME:?Задайте датасет}/${CONFIG_NAME:?Подключите конфиг движка}
WORK_DIR=${work_dir_override:-$OUTPUT_DIR/work}
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/evals

prepare_index_path() {
  local pair name dst dir tmp
  local -a pairs=("${USE_INDEX[@]}") names=()
  unset USE_INDEX
  INDEX_DIR=$OUTPUT_DIR/index
  INDEX_MOUNTS=()
  declare -gA INDEX_SOURCES=()
  if (( ! ${#pairs[@]} )); then
    if [[ -L $INDEX_DIR || -e $OUTPUT_DIR/use_index.txt ]]; then
      echo "Индекс $OUTPUT_DIR принадлежит другому конфигу" >&2
      return 1
    fi
    return 0
  fi
  for pair in "${pairs[@]}"; do
    name=${pair%%:*}
    dst=${pair#*:}
    if [[ ! $name =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ || $name == "$CONFIG_NAME" ||
          ! $dst =~ ^(/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)+$ || $dst == /work ||
          -n ${INDEX_SOURCES[$dst]:-} || " ${names[*]} " == *" $name "* ]]; then
      echo "Некорректный USE_INDEX: $pair" >&2
      return 1
    fi
    dir=generated/$DATASET_NAME/$name/index
    if [[ -L $dir || -L ${dir%/*} || ! -f $dir/.done ||
          ( ! -f $dir/manifest.json && ! -f $dir/index/manifest.json ) ]]; then
      echo "Нет готового индекса $dir" >&2
      return 1
    fi
    dir=$(realpath -- "$dir") || return
    names+=("$name")
    INDEX_SOURCES[$dst]=$dir
    INDEX_MOUNTS+=(--mount "type=bind,\"src=${dir//\"/\"\"}\",dst=$dst,readonly")
  done
  INDEX_DIR=${INDEX_SOURCES[/index]:-${INDEX_SOURCES[${pairs[0]#*:}]}}
  mkdir -p -- "$OUTPUT_DIR" || return
  if [[ -e $OUTPUT_DIR/index && ! -L $OUTPUT_DIR/index ]]; then
    echo "В $OUTPUT_DIR уже есть собственный индекс" >&2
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
