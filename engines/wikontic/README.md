# Wikontic

Wikidata-aligned GraphRAG: адаптер `wikontic_pipeline.py`, префиксы Qdrant
`wikontic_prefix.py`, проверка покрытия `graph_health.py`, канонический раннер
`wikontic_run.py` и локальные ответы по сохранённому индексу.

Все команды запускаются из корня репозитория.

## HTTP-сервис

Сервис принимает общий HTTP-контракт Natural RAG. Манифест хранится в
`--index-dir`, триплеты и алиасы — в отдельном persistent Qdrant. Для нового
индекса создаётся namespace `wikontic_<index_id>`. Для рестарта сохраните
каталог манифеста и Qdrant storage. Сервис сверит префикс, покрытие графа и
параметры векторов, загрузит Contriever и вернёт прежний ID. Если сборка
прервалась, временный манифест хранит её namespace и блокирует повторную сборку
в том же каталоге.

### Запуск в Docker

Подготовьте `.env` с `OPENAI_API_KEY`, `OPENAI_BASE_URL`,
`LLM_MODEL` для извлечения триплетов и `ANSWER_MODEL` для ответов.

```bash
docker build --build-context rest_api_rag=./rest_api_rag -t natural-rag-wikontic engines/wikontic
docker network create natural-rag-wikontic
docker volume create wikontic_qdrant
docker run -d --name wikontic-qdrant --network natural-rag-wikontic \
  -v wikontic_qdrant:/qdrant/storage qdrant/qdrant:v1.18.3
mkdir -p generated/wikontic-http-index
docker run --rm --name wikontic-api --network natural-rag-wikontic \
  --env-file .env -e WIKONTIC_QDRANT_URL=http://wikontic-qdrant:6333 \
  -v "$PWD/generated/wikontic-http-index:/index" -p 127.0.0.1:8080:8080 \
  natural-rag-wikontic
```

Образ фиксирует Python 3.12, CPU-сборку PyTorch и ревизию `facebook/contriever`.
Для `mode=structured` заранее подготовьте общую онтологию в том же Qdrant.
Порядок подготовки описан в разделе [CLI и постоянное хранилище](#cli-и-постоянное-хранилище).

### Запуск без Docker

Запустите persistent Qdrant отдельно. Для локального запуска CPU-сервиса
установите зависимости в отдельное окружение Wikontic и скачайте Contriever.

```bash
uv sync --project engines/wikontic --locked --no-dev
export HF_MODEL_PATH="$PWD/generated/contriever"
engines/wikontic/.venv/bin/hf download facebook/contriever \
  --revision 2bd46a25019aeea091fd42d1f0fd4801675cf699 --local-dir "$HF_MODEL_PATH" \
  --include '*.json' '*.txt' '*.bin'
export WIKONTIC_QDRANT_URL=http://127.0.0.1:6333
HF_HUB_OFFLINE=1 engines/wikontic/.venv/bin/python \
  engines/wikontic/serve.py --index-dir generated/wikontic-http-index
```

При запуске без Docker экспортируйте переменные LLM из примера выше
в окружение процесса. Для авторизации Qdrant сервер поддерживает
`WIKONTIC_QDRANT_API_KEY`. `POST /v1/index` принимает `mode` (`dynamic` по
умолчанию), `language` (`en` или `ru`), `normalize_llm_replies` (по умолчанию
включено). `POST /v1/answer` принимает `hop_depth` (по умолчанию 1),
`use_qualifiers`, `use_filtered_triplets`, `qa_collapsing` и
`debug`. К ответу добавляются доступные триплеты в текстовом виде. При
`debug=true` клиент сохраняет их, доступные ID документов и длительность в
`answers/<i>.debug.json`.

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path datasets/bl_tiny)
answers=generated/wikontic-http-run/bl_tiny/answers
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}" --params '{"mode":"dynamic","language":"ru"}'
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --startup-timeout 120 \
  --params '{"hop_depth":1}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/wikontic-http-run/bl_tiny/eval_results.json
```

Проверьте `curl -fsS http://127.0.0.1:8080/v1/health`. До сборки ожидается
`empty`, после сборки и рестарта с тем же томом — `ready` и прежний ID.

Для сохранённых бандлов используйте [проверку и локальный
раннер](local/README.md).

## CLI и постоянное хранилище

Для CLI подготовьте отдельное окружение с подходящей сборкой torch.
Все флаги доступны через `python engines/wikontic/wikontic_run.py --help`.

```bash
uv pip install -e . -r engines/wikontic/requirements-cli.txt
docker volume create qdrant_storage
docker run -d --name qdrant -p 127.0.0.1:6333:6333 \
  -v qdrant_storage:/qdrant/storage qdrant/qdrant:v1.18.3
export WIKONTIC_QDRANT_URL=http://127.0.0.1:6333
curl -fsS "$WIKONTIC_QDRANT_URL/healthz"
```

LLM задают переменные в порядке приоритета ниже. Для офлайн-режима нужен
`HF_MODEL_PATH` с теми же весами Contriever, что при индексации.

- Ключ берётся из `WIKONTIC_API_KEY`, `OPENAI_API_KEY`, `KEY` или `OPENROUTER_KEY`.
- Адрес берётся из `WIKONTIC_BASE_URL`, `OPENAI_BASE_URL` или `OPENROUTER_BASE_URL`
  (по умолчанию `https://api.openai.com/v1`).
- Модель задают `WIKONTIC_MODEL` или `LLM_MODEL` (по умолчанию `gpt-4o`).

### Индексация и повторные ответы

```bash
runner=(python engines/wikontic/wikontic_run.py --dataset-path datasets/bl_tiny)
data=(--mode dynamic --collection-prefix bl_tiny__gpt-4o__dynamic__corpus)
"${runner[@]}" "${data[@]}" --build-index --no-answer --metrics-dir generated/wikontic_bl_tiny/metrics
"${runner[@]}" "${data[@]}" --no-build-index --answer --hop-depth 1 \
  --answers-dir generated/wikontic_bl_tiny/answers
```

Для существующего графа укажите его `--collection-prefix`.
Для другого набора ответов задайте новый `--answers-dir`.
`--resume` включён по умолчанию. При `NO TRIPLETS STORED` или `empty_docs > 0`
повторите индексацию. Документы целиком попадают в LLM, длинные тексты
разбейте заранее.

Для `structured` один раз подготовьте общую онтологию в том же постоянном
Qdrant. В режиме `:memory:` данные исчезнут при выходе из процесса.

```bash
python engines/wikontic/setup_ontology.py --backend qdrant --qdrant-url "$WIKONTIC_QDRANT_URL"
"${runner[@]}" --mode structured --collection-prefix bl_tiny__structured__corpus --hop-depth 1 \
  --answers-dir generated/wikontic_structured/answers --metrics-dir generated/wikontic_structured/metrics
```

| Задача | Параметры CLI |
|---|---|
| Параллелизм | `--workers 1` соответствует последовательному апстриму. Используйте `--workers` для настройки параллелизма |
| Нормализация | `--no-normalize-llm-replies` отключает коррекцию формы. Сверяйте `triplet_shape_fixes` в сводке и `entity_shape_fixes` в логе ответов |
| Другие хранилища | `--qdrant-local-path` для каталога без сервера. Для `--backend-type mongo` нужен Atlas Vector Search |

Префикс CLI по умолчанию включает датасет, метку модели (если указана),
режим и scope. Для независимого повторного построения задайте уникальный
`--collection-prefix` и сохраните его для ответов. Физические имена проверяйте
через [sanitize_prefix](wikontic_prefix.py). Например, `meno-lite-0.1`
превратится в `meno-lite-0_1`. Онтология общая. При необходимости выделите
отдельный контейнер, том и порт для каждого индекса.

### Резервная копия и перенос

Для копии одной коллекции выберите её физическое имя из ответа Qdrant.
Задайте `COLLECTION`, затем возьмите `SNAPSHOT` из ответа на POST.

```bash
curl -fsS "$WIKONTIC_QDRANT_URL/collections"
url="$WIKONTIC_QDRANT_URL/collections/${COLLECTION:?Укажите коллекцию}"
curl -fsS -X POST "$url/snapshots"
curl -fsS "$url/snapshots/${SNAPSHOT:?Укажите имя снимка}" -o "$SNAPSHOT"
```

На новом экземпляре задайте адрес `TARGET_URL` и восстановите коллекцию.

```bash
curl -fsS -X POST -F "snapshot=@$SNAPSHOT" \
  "${TARGET_URL:?Укажите новый Qdrant}/collections/$COLLECTION/snapshots/upload?wait=true"
```

Для всего графа сохраните том остановленного Qdrant и восстановите его
в новый пустой том. Не открывайте один каталог двумя процессами Qdrant.

```bash
docker stop qdrant
docker run --rm -v qdrant_storage:/source:ro alpine tar czf - -C /source . > qdrant_backup.tar.gz
docker start qdrant
docker volume create qdrant_restored
docker run --rm -i -v qdrant_restored:/target alpine tar xzf - -C /target < qdrant_backup.tar.gz
```

Для HTTP сохраните также каталог манифеста.
