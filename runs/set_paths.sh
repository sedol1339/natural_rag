# Подключать заново для каждой пары датасета и конфигурации.
OUTPUT_DIR=generated/${DATASET_NAME:?Задайте датасет}/${CONFIG_NAME:?Подключите конфиг движка}
WORK_DIR=${work_dir_override:-$OUTPUT_DIR/work}
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/evals

prepare_index_path() {
  local source_config=${USE_INDEX:-} target=$OUTPUT_DIR/index
  # Следующий конфиг в том же сеансе может использовать собственный индекс.
  unset USE_INDEX INDEX_DIR
  if [[ -n $source_config ]]; then
    if [[ $source_config == */* || $source_config == . || $source_config == .. || $source_config == "$CONFIG_NAME" ]]; then
      printf 'Некорректный USE_INDEX: %s\n' "$source_config" >&2
      return 1
    fi
    local source_dir=generated/$DATASET_NAME/$source_config/index
    if [[ ! -f $source_dir/.done || ! -f $source_dir/manifest.json ]]; then
      printf 'Нет готового индекса в %s\n' "$source_dir" >&2
      return 1
    fi
    mkdir -p -- "$OUTPUT_DIR" || return
    if [[ ! -e $target && ! -L $target ]]; then
      ln -sT -- "../$source_config/index" "$target" || [[ -L $target ]] || return 1
    fi
    if [[ ! -L $target || ! $target -ef $source_dir ]]; then
      printf '%s уже существует и не является ссылкой на %s\n' "$target" "$source_dir" >&2
      return 1
    fi
  fi
  INDEX_DIR=$target
}

prepare_index_path
