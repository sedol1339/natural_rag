# Диагностика сохранённого индекса Wikontic

## Визуализация графа эксперимента

`render_graph.py` читает триплеты по namespace из `index/manifest.json` и
строит SVG с силовой укладкой Graphviz (`sfdp`). Размер узла зависит от числа
соседей. Подписи видны у самых связных узлов. Названия всех сущностей и
типы отношений доступны при наведении. Параллельные отношения между одной
парой узлов объединяются в одну стрелку с перечислением типов отношений.
`--labels` управляет числом подписей. Оформление SVG общее с RAGU и FastGraphRAG.

Для работающей базы укажите `--qdrant-url` или `WIKONTIC_QDRANT_URL`.
Для сохранённой базы остановите контейнер, чтобы хранилище открывал один процесс,
и укажите бинарник той же версии Qdrant, с которой создан индекс.

```bash
python engines/wikontic/analysis/render_graph.py \
  --index-dir generated/bl_medium/wikontic/index \
  --qdrant-bin /path/to/qdrant
```

Результат по умолчанию сохраняется в `graph.svg` рядом с `index/`.

## Проверки индекса

Подготовьте бандл с манифестом и хранилищем Qdrant. Команды выполняйте из
корня проекта в Bash на Ubuntu. Для каждого бандла
повторяйте эти проверки до первого платного запроса.

## Подготовка

В отдельном окружении для диагностики установите зависимости. Возьмите ту же ревизию
Contriever, что использовалась для индексации. Другая версия может изменить
поиск без видимой ошибки. Пример предполагает копию весов в `models/contriever`.

```bash
python -m pip install -e . -r engines/wikontic/analysis/requirements.txt tiktoken
export HF_MODEL_PATH="$PWD/models/contriever"
export WIKONTIC_DEVICE=cuda  # или cpu
export QDRANT_BIN="$PWD/qdrant"
curl -fLO https://github.com/qdrant/qdrant/releases/download/v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz
tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz
chmod +x "$QDRANT_BIN"
"$QDRANT_BIN" --version
```

Скрипты сами запускают и останавливают Qdrant. Не открывайте одно хранилище
двумя процессами. Если бандл упакован, распакуйте его в отдельный каталог.

```bash
bundle="${BUNDLE_DIR:?Укажите путь к распакованному бандлу}"
analysis_dir=engines/wikontic/analysis
```

## 1. Проверить граф

```bash
python "$analysis_dir/validate_index.py" --bundle "$bundle"
```

При ненулевом коде остановитесь. Проверьте `manifest.json`, каталог
`qdrant_storage/<RUN_ID>/`, лог `validate_qdrant.log` и покрытие справочников.
Даже при `failures=0` у графа может отсутствовать часть `entity_aliases`.

Если потеряны именно алиасы, оцените объём восстановления на копии бандла.

```bash
python engines/wikontic/extensions/backfill_entity_aliases.py --bundle "$bundle" --dry-run
```

Без `--dry-run` скрипт изменяет индекс. Он добавляет имена сущностей из триплетов
как собственные алиасы. Так нельзя восстановить утраченные варианты написания.
Отметьте восстановление в отчёте и повторите валидацию.

## 2. Подобрать глубину обхода

```bash
python "$analysis_dir/measure_hop_depth.py" --bundle "$bundle"
```

Обычный режим включает в промпт все достигнутые триплеты. Увеличение глубины на общем графе может исчерпать окно модели. Проверьте
столбец `ХАБ` вместе с p90 для разных размеров начальной группы сущностей.
Например, в одном прогоне на глубине 2 один узел `cancer` дал 116 007 токенов.

Скрипт оставляет 16 384 из 128 000 токенов под ответ. Сверьте бюджет со своей
моделью. Если ни одна глубина не прошла проверку, скрипт всё равно предлагает
глубину 1. При превышении бюджета на первом шаге остановитесь.

## Прогон датасета

Запустите [HTTP-сервер Wikontic](../README.md) с HTTP-манифестом и
соответствующим Qdrant storage. Для старого бандла без HTTP-манифеста
соберите индекс из исходного датасета через `natural_rag_evals index`.
Проверьте `ready` в `GET /v1/health` и укажите глубину из результатов
диагностики в JSON-параметрах запроса.

```bash
python -m natural_rag_evals infer --url http://127.0.0.1:8080 \
  --dataset-path "${DATASET_PATH:?Укажите путь к исходному датасету}" \
  --answers-dir "${ANSWERS_DIR:?Укажите каталог ответов}" \
  --params "{\"hop_depth\":${HOP_DEPTH:?Укажите проверенную глубину},\"debug\":true}"
```

Для оценки используйте `natural_rag_evals evaluate` с тем же датасетом
и каталогом ответов. При смене глубины задайте новый `--answers-dir`.
