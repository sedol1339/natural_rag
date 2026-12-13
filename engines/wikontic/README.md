# Wikontic

Wikidata-aligned GraphRAG: адаптер `wikontic_pipeline.py`, префиксы Qdrant
`wikontic_prefix.py`, проверка покрытия `graph_health.py`, канонический раннер
`wikontic_run.py`, локальные ответы по экспортированному индексу и SLURM-пресеты.

Все команды запускаются из корня репозитория.

## HTTP-сервис для `scope=corpus`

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
docker build -t natural-rag-wikontic engines/wikontic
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
Порядок подготовки описан ниже и в [кластерном README](../../cascade/wikontic/README.md).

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

Сервер читает настройки LLM из тех же переменных, что и CLI, и поддерживает
`WIKONTIC_QDRANT_API_KEY`. Для индексации поддерживаются `mode` (`dynamic` по
умолчанию), `language` (`en` или `ru`) и `normalize_llm_replies` (по умолчанию
включено). Для ответа доступны `hop_depth` (по умолчанию 1), `short_answers`,
`use_qualifiers`, `use_filtered_triplets` и `qa_collapsing`. К ответу добавляются
доступные триплеты в текстовом виде.

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path datasets/bl_tiny --output-dir generated/wikontic-http-run)
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}" --params '{"mode":"dynamic","language":"ru"}'
"${client[@]}" infer "${data[@]}" "${api[@]}" --startup-timeout 120 \
  --params '{"hop_depth":1,"short_answers":true}'
"${client[@]}" evaluate "${data[@]}" --no-judge
```

Для экспортированных кластерных бандлов используйте [проверку и локальный
раннер](local/README.md). Режим `per_sample` поддерживает канонический CLI.

## Установка

```bash
uv pip install -e . -r engines/wikontic/requirements-cli.txt
```

Зависимости CLI включают torch, `transformers>=4.40,<5`, Qdrant и MongoDB clients.
Transformers 5 несовместим с используемым конфигом GigaChat. Для GPU нужна
подходящая CUDA-сборка torch; на кластере сначала ставится vLLM, затем зависимости CLI,
чтобы не скачивать второй torch.

## Dynamic mode

Dynamic не требует предварительной онтологии:

```bash
python engines/wikontic/wikontic_run.py \
  --dataset-path datasets/bl_tiny \
  --mode dynamic \
  --qdrant-url ":memory:" \
  --output-dir generated/wikontic_bl_tiny
```

## Structured mode

Сначала один раз постройте Wikidata ontology:

```bash
python engines/wikontic/setup_ontology.py \
  --backend qdrant --qdrant-url ":memory:"

python engines/wikontic/wikontic_run.py \
  --dataset-path datasets/bl_tiny \
  --mode structured \
  --qdrant-url ":memory:" \
  --output-dir generated/wikontic_bl_tiny
```

На кластере используйте `cascade/wikontic/build_ontology.sh`: persistent ontology
копируется в последующие structured-прогоны.

## Аргументы

| Argument | Env | Default | Description |
|---|---|---|---|
| `--mode` | `WIKONTIC_MODE` | `dynamic` | `dynamic` или `structured` |
| `--scope` | `WIKONTIC_SCOPE` | `corpus` | Один corpus graph или `per_sample` graph на вопрос |
| `--per-sample-docs` | `WIKONTIC_PER_SAMPLE_DOCS` | `20` | Gold docs + детерминированные distractors на sample |
| `--workers` | `WIKONTIC_WORKERS` | `1` | Параллельная индексация; апстрим последовательный |
| `--resume` / `--no-resume` | `WIKONTIC_RESUME` | on | Пропускать готовые `(sample_id, source_text_id)` |
| `--collection-prefix` | `WIKONTIC_COLLECTION_PREFIX` | dataset/model/mode/scope | Namespace триплет-коллекций |
| `--triplets-db-name` | `WIKONTIC_TRIPLETS_DB_NAME` | `triplets_db` | База триплетов MongoDB |
| `--ontology-db-name` | `WIKONTIC_ONTOLOGY_DB_NAME` | `wikidata_ontology` | База онтологии |
| `--qdrant-local-path` | `WIKONTIC_QDRANT_LOCAL_PATH` | — | Server-less persistent Qdrant |
| `--qdrant-timeout` | — | `120` | Таймаут клиента для медленной сетевой ФС |
| `--hf-model-path` | `HF_MODEL_PATH` | — | Локальный `facebook/contriever`, обязателен offline |
| `--qa-collapsing` | `WIKONTIC_QA_COLLAPSING` | off | Ответ через question decomposition |
| `--use-qualifiers` | `WIKONTIC_USE_QUALIFIERS` | on | Как в опубликованной оценке Wikontic |
| `--normalize-llm-replies` / `--no-normalize-llm-replies` | `WIKONTIC_NORMALIZE_LLM_REPLIES` | on | Нормализовать форму ответов LLM при извлечении триплетов и распознавании сущностей |
| `--limit-docs`, `--limit-questions` | `LIMIT_DOCS`, `LIMIT_QUESTIONS` | — | Smoke-срез |
| `--timing` / `--no-timing` | — | on | `index_timing.jsonl` и `index_summary.json` |

`--index-model`, `--short-answers`, `--force`, endpoints и раскладка результатов
общие с другими раннерами: см.
[natural_rag_evals/README.md](../../natural_rag_evals/README.md).

### Важные особенности

- Эмбеддер зашит как `facebook/contriever` (768 dim). OpenAI-compatible embedding
  endpoint не используется; `HF_MODEL_PATH` задаёт локальные веса. Они должны
  совпадать с весами индексации, иначе retrieval тихо деградирует.
- Физические имена коллекций жёстко заданы внутри aligners, поэтому
  `wikontic_prefix.py` добавляет `--collection-prefix` к каждой триплет-коллекции.
  При проверке физического имени используйте `sanitize_prefix` из того же
  модуля. Например, фрагмент `meno-lite-0.1` становится `meno-lite-0_1`.
  `RUN_ID` сохраняет точку. Онтология намеренно общая и не префиксуется.
- Mongo backend требует Atlas Vector Search (`create_search_index`,
  `$vectorSearch`). MongoDB Community не подходит.
- Chunker отсутствует: документ целиком отправляется в LLM. Режьте большие
  корпуса при подготовке через
  `natural_rag_evals/evaluation/prepare_graphrag_bench.py`.
- `--short-answers` дописывает инструкцию к вопросу, поскольку prompt находится
  в установленном пакете. Это отличается от замены prompt template в RAGU.
- Полная индексация MuSiQue занимает примерно 4.3 суток в один поток. Перед
  длинным прогоном оцените GPU-стоимость и риск и выполните smoke.
- `NO TRIPLETS STORED` и `empty_docs > 0` означают документы, которые завершились
  без внешней ошибки, но не попали в граф. Повторный запуск с resume их добирает.
- `triplet_shape_fixes` в сводке индексации считает исправления формы при
  извлечении триплетов. `entity_shape_fixes` считается отдельно и выводится в
  логе ответов. Указывайте режим нормализации, если сравниваете результаты с
  апстримом.

## Scope графа

`corpus` создаёт один граф на весь корпус (`sample_id=None`). `per_sample`
повторяет опубликованную Wikontic QA-оценку: отдельный небольшой граф на вопрос,
поиск фильтруется по `sample_id`. Для дедуплицированного MuSiQue берутся gold
документы и детерминированные distractors до `WIKONTIC_PER_SAMPLE_DOCS`.

В `per_sample` единиц индексации больше, чем документов корпуса (498 × 20 = 9960
против 5966): абзацы повторяются в разных samples. Скорость двух scope напрямую
сравнивать нельзя.

## Persistent Qdrant

Для локального Docker-окружения (на NSU cluster Docker запрещён):

```bash
docker volume create qdrant_storage
docker run -d --name qdrant -p 6333:6333 \
  -v qdrant_storage:/qdrant/storage qdrant/qdrant
curl http://localhost:6333/health
```

Индексация и последующие ответы:

```bash
python engines/wikontic/wikontic_run.py \
  --dataset-path datasets/bl_tiny --mode dynamic \
  --qdrant-url http://localhost:6333 \
  --output-dir generated/wikontic_bl_tiny

python engines/wikontic/wikontic_run.py \
  --dataset-path datasets/bl_tiny --mode dynamic \
  --qdrant-url http://localhost:6333 \
  --no-build-index --answer
```

Остановка и перезапуск: `docker stop qdrant`, `docker start qdrant`.

### Несколько индексов

При `sample_id=None` поиск без префиксов проходил бы по всем коллекциям Qdrant и
мог смешивать датасеты. Оставляйте автоматический `--collection-prefix` или
задайте его явно. Альтернатива — отдельный контейнер, порт и volume на датасет:

```bash
docker run -d --name qdrant_bl_tiny -p 6333:6333 \
  -v qdrant_bl_tiny:/qdrant/storage qdrant/qdrant
docker run -d --name qdrant_multiq -p 6334:6333 \
  -v qdrant_multiq:/qdrant/storage qdrant/qdrant
```

Никогда не запускайте два Qdrant над одной storage-директорией на сетевой ФС:
блокировки NFS ненадёжны и данные могут быть повреждены.

### Snapshot и перенос

```bash
curl -X POST http://localhost:6333/collections/triplets_db/snapshots
docker cp qdrant:/qdrant/storage/snapshots/triplets_db/<name>.snapshot \
  ./triplets_db.snapshot
curl -X POST -F "snapshot=@triplets_db.snapshot" \
  "http://localhost:6333/collections/upload?wait=true"
```

Резервная копия всего volume:

```bash
docker run --rm -v qdrant_storage:/source alpine \
  tar czf - -C /source . > qdrant_backup.tar.gz
docker run --rm -v qdrant_storage:/target alpine \
  tar xzf - -C /target < qdrant_backup.tar.gz
```

Для кластерных прогонов предпочтителен `cascade/wikontic/export_index.sh`: его bundle
содержит не только Qdrant storage, но и manifest, timing, dataset и лог.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `WIKONTIC_API_KEY` | — | LLM API key |
| `WIKONTIC_BASE_URL` | `https://api.openai.com/v1` | LLM endpoint |
| `WIKONTIC_MODEL` | — | LLM model |
| `WIKONTIC_MODE` | `dynamic` | `dynamic` / `structured` |
| `WIKONTIC_STORAGE_BACKEND` | `qdrant` | `qdrant` / `mongo` |
| `WIKONTIC_QDRANT_URL` | `:memory:` | Qdrant URL |
| `WIKONTIC_HOP_DEPTH` | `5` | Глубина обхода |
| `HF_MODEL_PATH` | — | Локальный contriever |

Fallback ключа: `WIKONTIC_API_KEY` → `OPENAI_API_KEY` → `KEY` →
`OPENROUTER_KEY`; endpoint: `WIKONTIC_BASE_URL` → `OPENAI_BASE_URL` →
`OPENROUTER_BASE_URL`; модель: `WIKONTIC_MODEL` → `LLM_MODEL` → `gpt-4o`.

## Дальнейшие процедуры

- [Кластер: окружения, smoke, пресеты, экспорт и troubleshooting](../../cascade/wikontic/README.md)
- [Локально: проверка bundle, hop depth, preflight, ответы и оценка](local/README.md)
