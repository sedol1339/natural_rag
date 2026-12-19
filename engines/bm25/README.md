# BM25 RAG

Лексический бейзлайн для QA. Использует такое же разбиение на чанки и тот же
промпт генерации, что и [Dense](../dense/README.md). Индексация выполняется
локально в SQLite FTS5. Разбиение по умолчанию использует окна по 512
токенов `cl100k_base` с перекрытием 64. Поиск по заголовкам и тексту чанков
выполняется по отдельным словам вопроса с объединением через OR. Токенизатор
`unicode61` учитывает кириллицу и латиницу без стемминга. Генератор получает
до 10 лучших фрагментов.

## Запуск

Соберите образ из корня репозитория.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag \
  -t natural-rag-bm25 ./engines/bm25
```

[Конфиг bm25](configs/bm25.sh) запускает Qwen3.6-35B-A3B BF16 через vLLM.
В окружении общего клиента выполните нужные этапы.

```bash
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/bm25/configs/bm25.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --run-dir "$OUTPUT_DIR"
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
```

Для прогона с оценкой используйте блок `RUN_BM25` из
[сценария экспериментов](../../runs/all_experiments.sh).

## Реранкинг

[Конфиг bm25_rerank](configs/bm25_rerank.sh) запускает Qwen3-Reranker-0.6B
через vLLM. Подготовьте веса в `$MODELS_DIR/Qwen3-Reranker-0.6B`.
Движок отбирает до 30 кандидатов по BM25, пересортировывает их батчами
до четырёх пар и передаёт 10 лучших генератору. Если `top_k` больше 30,
пул кандидатов расширяется до `top_k`. В `extra.context` сохраняются
исходный BM25 score и `rerank_score`.

Блок `RUN_BM25_RERANK` в сценарии экспериментов использует готовый индекс
`bm25` выбранного датасета через `USE_INDEX=bm25`. При прямом запуске
сервера флаг `--rerank-model` указывает модель на том же прокси, что и
генератор.

## Параметры

`--chunk-size` и `--chunk-overlap` задают разбиение при построении индекса.
Индекс сохраняется в каталоге `INDEX_DIR` и открывается повторно после
перезапуска. При изменении разбиения нужно переиндексировать документы.
`--top-k` задаёт число фрагментов, которое можно переопределить через
`--params '{"top_k": 5}'` при инференсе. `extra.context` содержит найденные
фрагменты с ID документов, заголовками и BM25 scores. Чем выше score, тем
выше фрагмент в выдаче.
