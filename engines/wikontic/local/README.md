# Ответы по вывезенному индексу Wikontic

Начните с [экспорта на Каскаде](../../../cascade/README.md#экспорт-wikontic).
Ниже приведён пример для GraphRAG-Bench medical, проиндексированного gpt-oss-20b.
Команды выполняйте из корня проекта в Bash на Ubuntu. Для каждого бандла
повторяйте все три проверки до первого платного запроса.

## Подготовка

В отдельном окружении CLI установите зависимости. Возьмите ту же ревизию
Contriever, что использовалась для индексации. Другая версия может изменить
поиск без видимой ошибки. Пример предполагает копию весов в `models/contriever`.

```bash
python -m pip install -e ".[judge]" -r engines/wikontic/requirements-cli.txt tiktoken
export HF_MODEL_PATH="$PWD/models/contriever"
export WIKONTIC_DEVICE=cuda  # или cpu
export QDRANT_BIN="$PWD/qdrant"
curl -fLO https://github.com/qdrant/qdrant/releases/download/v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz
tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz
chmod +x "$QDRANT_BIN"
"$QDRANT_BIN" --version
```

Скрипты сами запускают и останавливают Qdrant. Не открывайте одно хранилище
двумя процессами. Для повторной распаковки используйте новый каталог.

```bash
run=wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus
dest=$(mktemp -d "$HOME/wikontic.XXXXXXXX")
scp "sse@${CLUSTER_HOST:?Укажите адрес Каскада}:${EXPORT_DIR:?Укажите путь экспорта на Каскаде}/$run.tar.gz" "$dest/"
tar xzf "$dest/$run.tar.gz" -C "$dest"
bundle="$dest/$run"
local_dir=engines/wikontic/local
```

## 1. Проверить граф

```bash
python "$local_dir/validate_index.py" --bundle "$bundle"
```

При ненулевом коде остановитесь. Проверьте `manifest.json`, каталог
`qdrant_storage/<RUN_ID>/`, лог `validate_qdrant.log` и покрытие справочников.
Даже при `failures=0` у графа может отсутствовать часть `entity_aliases`.

Если потеряны именно алиасы, оцените объём восстановления на копии бандла.

```bash
python "$local_dir/backfill_entity_aliases.py" --bundle "$bundle" --dry-run
```

Без `--dry-run` скрипт изменяет индекс. Он добавляет имена сущностей из триплетов
как собственные алиасы. Так нельзя восстановить утраченные варианты написания.
Отметьте восстановление в отчёте и повторите валидацию.

## 2. Подобрать глубину обхода

```bash
python "$local_dir/measure_hop_depth.py" --bundle "$bundle"
```

Обычный режим включает в промпт все достигнутые триплеты. Глубина CLI по
умолчанию равна 5 и на общем графе может исчерпать окно модели. Проверьте
столбец `ХАБ` вместе с p90 для разных размеров начальной группы сущностей.
Например, в одном прогоне на глубине 2 один узел `cancer` дал 116 007 токенов.

Скрипт оставляет 16 384 из 128 000 токенов под ответ. Сверьте бюджет со своей
моделью. Если ни одна глубина не прошла проверку, скрипт всё равно выводит
`--hop-depth 1`. При превышении бюджета на первом шаге остановитесь.

## 3. Проверить параметры без API

Задайте `HOP_DEPTH` по результатам измерения. Режим, scope, префикс коллекций
и модель индексации скрипт читает из манифеста. Датасет ищет сначала в бандле,
затем в репозитории. При необходимости укажите исходный каталог через
`--dataset-path`. Порядок вопросов должен совпадать с исходным.

```bash
args=(--bundle "$bundle" --model gpt-4o-mini --hop-depth "${HOP_DEPTH:?Укажите проверенную глубину}")
python "$local_dir/answer_from_index.py" "${args[@]}" --preflight-only
```

Проверьте путь к датасету, модель, префикс и число точек в коллекциях.
Ошибочный префикс может дать пустую выдачу на всех вопросах. При ошибке
preflight вернитесь к проверке бандла.

## Генерация и оценка

Только после успешных проверок задайте `OPENAI_BASE_URL` и `OPENAI_API_KEY`.
Для MuSiQue и BioASQ добавьте `--short-answers` в массив `args` до preflight.
Для GraphRAG-Bench оставьте развёрнутые ответы.

```bash
python "$local_dir/answer_from_index.py" "${args[@]}"
```

Ответы лежат в `generated/<RUN_ID>__<ответчик>/<dataset>/<builder>/answers/`.
Повторный запуск пропускает готовые файлы. `--force` перегенерирует ответы.
При смене глубины или формата задайте новый `--output-dir`.
При `Empty answer` проверьте `supporting_triplets`. Если их нет, проверьте
покрытие и поиск, иначе изучите триплеты и `reply`. По умолчанию успешные
ответы сопровождаются `<i>.context.json` с триплетами и `n_triplets`.

Для примера выше используйте тот же датасет, что напечатал preflight.

```bash
dataset="$bundle/datasets/graphrag_bench_medical"
[[ -d "$dataset" ]] || dataset=datasets/graphrag_bench_medical
data=(--dataset-path "$dataset" --output-dir "generated/${run}__gpt-4o-mini" --index-model gpt-oss-20b)
python -m natural_rag_evals evaluate "${data[@]}" --no-judge
python natural_rag_evals/evaluation/build_graphrag_bench_input.py "${data[@]}"
python "$local_dir/report_refusals.py" "${data[@]}"
```

Проверьте `with retrieved context: N/M`, выполните
[официальную оценку](../../../natural_rag_evals/README.md#оценка-graphrag-benchmark)
и соберите отчёт.

```bash
python natural_rag_evals/report_results.py "${data[@]}" --hop-depth "$HOP_DEPTH"
```

Укажите долю отказов `None` и покрытие корпуса. Например, в одном сравнении
у gpt-oss-20b в граф попали 263 из 264 документов, у Qwen2.5-7B — 256,
у meno-lite — 216. Пропуски влияют на качество независимо от ответчика.
Сравнивайте retrieval только при одинаковом покрытии контекстом.
`--qa-collapsing` не возвращает опорные триплеты.
