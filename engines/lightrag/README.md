# LightRAG

## HTTP-сервер в Docker

Из корня репозитория соберите образ и запустите пример с новым индексом.
Для клиента используется окружение корневого проекта.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-lightrag engines/lightrag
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
- `POST /v1/index` принимает `params: {}`, корпус и необязательное поле
  `agent_description` в одном JSON-запросе размером до 16 МиБ. Движок
  сохраняет описание в манифесте и добавляет его в системный промпт
  генерации ответа. Для индексации нужен пустой каталог.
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
Для новой сборки выделите другой пустой каталог. Индексы без HTTP-манифеста пересоберите в новом каталоге через
`python -m natural_rag_evals index`.

Ту же точку входа можно запустить без Docker на Linux.

```bash
uv sync --project engines/lightrag --locked
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/serve.py --index-dir /path/to/index
```

Сквозной HTTP-тест с фиксированными ответами моделей запускается из корня.
С `NATURAL_RAG_LIGHTRAG_IMAGE=natural-rag-lightrag` тест работает
в собранном образе на Linux. Без этой переменной тест запускает сервер
в окружении движка.

```bash
engines/lightrag/.venv/bin/python -m unittest discover -s tests/integration -p test_lightrag_api.py
```

## Проверка перенесённого индекса

```bash
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/lightrag_bl_tiny/bl_tiny/index \
  --make-dirs

# Полный probe требует живой embedder и LLM
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/lightrag_bl_tiny/bl_tiny/index \
  --probe
```

Offline-проверка ищет `graph_chunk_entity_relation.graphml`, `vdb_entities.json`,
`vdb_relationships.json` и `vdb_chunks.json`.
