# Подключать заново для каждой пары датасета и конфигурации.
OUTPUT_DIR=generated/${DATASET_NAME:?Задайте датасет}/${CONFIG_NAME:?Подключите конфиг движка}
WORK_DIR=${work_dir_override:-$OUTPUT_DIR/work}
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/evals

prepare_index_path() {
  local source_config=${USE_INDEX:-}
  # Следующий конфиг в том же сеансе может использовать собственный индекс.
  unset USE_INDEX INDEX_DIR
  if [[ -n $source_config ]]; then
    if [[ $source_config == */* || $source_config == . || $source_config == .. || $source_config == "$CONFIG_NAME" ]]; then
      printf 'Некорректный USE_INDEX: %s\n' "$source_config" >&2
      return 1
    fi
    local source_dir=generated/$DATASET_NAME/$source_config
    if [[ ! -f $source_dir/index/.done || ! -f $source_dir/index/manifest.json ]]; then
      printf 'Нет готового индекса в %s/index\n' "$source_dir" >&2
      return 1
    fi
    local artifact target
    local -a artifacts=(index)
    # У старых прогонов часть логов может отсутствовать.
    for artifact in requests/index index_timing.json index.log; do
      if [[ -e $source_dir/$artifact ]]; then
        artifacts+=("$artifact")
      fi
    done
    for artifact in "${artifacts[@]}"; do
      target=$OUTPUT_DIR/$artifact
      if [[ -e $target || -L $target ]] && [[ ! -L $target || ! $target -ef $source_dir/$artifact ]]; then
        printf '%s уже существует и не является ссылкой на %s/%s\n' "$target" "$source_dir" "$artifact" >&2
        return 1
      fi
    done
    for artifact in "${artifacts[@]}"; do
      target=$OUTPUT_DIR/$artifact
      [[ -L $target ]] && continue
      mkdir -p -- "${target%/*}" || return
      ln -srT -- "$source_dir/$artifact" "$target" || [[ -L $target && $target -ef $source_dir/$artifact ]] || return 1
    done
  fi
  INDEX_DIR=$OUTPUT_DIR/index
}

prepare_index_path
