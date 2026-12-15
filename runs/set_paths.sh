# Подключать заново для каждой пары датасета и конфигурации.
OUTPUT_DIR=generated/${DATASET_NAME:?Задайте датасет}/${CONFIG_NAME:?Подключите конфиг движка}
INDEX_DIR=$OUTPUT_DIR/index
WORK_DIR=${work_dir_override:-$OUTPUT_DIR/work}
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/eval_results.json
