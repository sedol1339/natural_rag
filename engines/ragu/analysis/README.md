# Диагностика и анализ RAGU

Команды запускаются из корня репозитория.

## Проверка готового индекса

```bash
# Проверка обязательных файлов и создание каталогов при необходимости
python engines/ragu/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/ragu_bl_tiny/bl_tiny/gpt-oss-20b/index \
  --make-dirs

# Загрузить индекс и ответить на вопрос 0
python engines/ragu/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/ragu_bl_tiny/bl_tiny/gpt-oss-20b/index \
  --probe
```

Offline-проверка ищет `knowledge_graph.gml`, `vdb_*.json` и `kv_chunks.json`
и показывает сохранённый `embedding_dim`. `--probe` использует эмбеддер и LLM
и проверяет загрузку графа без переиндексации.

## Проверка эмбеддера

Запустите [OpenAI-совместимый эмбеддер](../README.md#openai-совместимый-эмбеддер-на-своей-машине)
и сверьте его векторы с готовым индексом.

```bash
.venv_embed/Scripts/python engines/ragu/analysis/check_embedder.py \
  --index-dir "$INDEX_DIR"
```

## Проверка переноса решений

`replay_decisions.py` повторяет решения Meno-Lite из файла калибровки без запуска
decision model и сравнивает контексты с выбранным прогоном.

```bash
EMBED_BASE_URL=http://127.0.0.1:8002/v1 \
  python engines/ragu/analysis/replay_decisions.py --dataset-path "datasets/$DATASET" \
    --index-dir "$INDEX_DIR" --reference-dir "$REFERENCE_DIR" \
    --calib decisions.jsonl --ids 0-19
```

## Диагностика retrieval

```bash
python engines/ragu/analysis/gold_recall.py --dataset "$DATASET" base dm_h2p30_na --ids 0-99
python engines/ragu/analysis/graph_reachability.py --dataset-path "datasets/$DATASET" --index-dir "$INDEX_DIR" --ids 0-99
python engines/ragu/analysis/ppr_reachability.py --dataset-path "datasets/$DATASET" --index-dir "$INDEX_DIR" --ids 0-99
```

`gold_recall.py` считает долю gold-документов в контексте.
`graph_reachability.py` показывает достижимость gold-чанков за 0–3 хопа и
кандидатов на каждом шаге. `ppr_reachability.py` проверяет, поднимает ли
Personalized PageRank gold-чанки выше косинуса. Для проверки достижимости
и PPR достаточно эмбеддера.

| Скрипт | Назначение |
|---|---|
| [retrieval_funnel.py](retrieval_funnel.py) | Диагностика этапов retrieval |
| [refill_contexts.py](refill_contexts.py) | Дозаполнение сохранённых контекстов |
| [oracle_reader.py](oracle_reader.py) | Oracle-чтение по графу |

## Анализ калибровки decision model

[`harvest_decisions.py`](harvest_decisions.py) собирает промпты, метки и оценки
из LLM-кэшей. [`rescore_decisions.py`](rescore_decisions.py) переоценивает промпты
выбранной моделью. [`calibration_report.py`](calibration_report.py) рассчитывает
Brier, ECE, AUROC, AURC и Platt scaling.
[Команды для эксперимента с Brier](../extensions/README.md).
