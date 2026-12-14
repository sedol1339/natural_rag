# LightRAG

## HTTP-сервер в Docker

Из корня репозитория соберите образ и запустите пример с новым индексом.
Для клиента используется окружение корневого проекта.

```bash
docker build --build-context rest_api_rag=./rest_api_rag -t natural-rag-lightrag engines/lightrag
DATASET_PATH=datasets/bl_tiny INDEX_DIR=generated/light-01/bl_tiny/index \
  ANSWERS_DIR=generated/light-01/bl_tiny/answers bash examples/lightrag.sh
```

Перед запуском заполните `.env.lightrag`. Серверу нужны `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, `LLM_MODEL`, `EMBED_MODEL` и `EMBEDDING_DIM` вашего
OpenAI-совместимого провайдера. `EMBED_BASE_URL` нужен, если у эмбеддера
отдельный адрес. Адреса должны быть доступны из контейнера.
`LLM_CACHE=false` отключает кэш
ответов, `MAX_PARALLEL_INSERT` задаёт параллелизм индексации.

Пример публикует порт 8080 на localhost, монтирует
`generated/light-01/bl_tiny/index` в `/index`, строит индекс, записывает
ответы. Для оценки используйте общий LLM-судью. Укажите пути через
`DATASET_PATH`, `INDEX_DIR` и `ANSWERS_DIR`. Переменные
`LIGHTRAG_PORT`, `LIGHTRAG_ENV_FILE` и `LIGHTRAG_QUERY_PARAMS`
позволяют переопределить значения примера.

- `GET /v1/health` сообщает `empty` или `ready`. После успешной сборки
  `ready` содержит постоянный ID индекса, версию движка и отпечаток корпуса.
- `POST /v1/index` принимает `params: {}` и корпус в одном JSON-запросе
  размером до 16 МиБ. Для индексации нужен пустой каталог.
- `POST /v1/answer` принимает `params: {"query_mode":"hybrid","debug":false}`.
  Доступны `naive`, `local`, `global`, `hybrid` и `mix`. С пустыми
  `params` используется `QUERY_MODE`, по умолчанию `naive`. При `debug=true`
  ответ содержит доступный retrieval-контекст и длительность генерации;
  общий клиент сохраняет объект в `answers/<i>.debug.json`.

Для повторного использования запустите контейнер с тем же томом и теми
же настройками моделей, `QUERY_MODE` и `LLM_CACHE`.
Вызовите `python -m natural_rag_evals infer` с URL сервера, тем же датасетом
и нужным `--params`. Для нового набора параметров укажите новый
`--answers-dir`. Незавершённая сборка оставляет `manifest.json.tmp`.
Для новой сборки выделите другой пустой каталог. Уже существующий индекс
без HTTP-манифеста можно проверять и открывать через старый CLI ниже.

Ту же точку входа можно запустить без Docker на Linux.

```bash
uv sync --project engines/lightrag --locked
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/serve.py --index-dir /path/to/index
```

Проверка CLI и HTTP с фиксированными ответами моделей выполняется из корня.
С `NATURAL_RAG_LIGHTRAG_IMAGE=natural-rag-lightrag` HTTP-часть теста работает
в собранном образе на Linux. Без этой переменной тест запускает сервер
в окружении движка.

```bash
engines/lightrag/.venv/bin/python -m unittest discover -s tests/integration -p test_lightrag_parity.py
```

## CLI с локальным индексом

```bash
uv sync --project engines/lightrag --locked
uv pip install --python engines/lightrag/.venv/bin/python -e . "httpx[socks]"

engines/lightrag/.venv/bin/python engines/lightrag/lightrag_run.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/lightrag_bl_tiny/bl_tiny/index \
  --answers-dir generated/lightrag_bl_tiny/bl_tiny/answers \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model openai/gpt-4o-mini \
  --embed-model emb-openai/text-embedding-3-small \
  --embedding-dim 1536 \
  --query-mode naive
```

`--query-mode`: `naive`, `local`, `global`, `hybrid`, `mix`.
Для разных графов укажите разные `--index-dir`. `--no-llm-cache` заставляет заново генерировать ответы, если
в перенесённом индексе оказался старый response cache.

## Проверка перенесённого индекса

```bash
engines/lightrag/.venv/bin/python engines/lightrag/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/lightrag_bl_tiny/bl_tiny/index \
  --make-dirs

# Полный probe требует живой embedder и LLM
engines/lightrag/.venv/bin/python engines/lightrag/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/lightrag_bl_tiny/bl_tiny/index \
  --probe
```

Offline-проверка ищет `graph_chunk_entity_relation.graphml`, `vdb_*.json`,
`kv_store_*.json` и показывает сохранённую размерность эмбеддинга.
