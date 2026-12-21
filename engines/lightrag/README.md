# LightRAG

## HTTP-сервер в Docker

Из корня репозитория соберите образ и запустите пример с новым индексом.
Для клиента используется окружение корневого проекта.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag \
  --build-context retrieval=./engines/shared/components/retrieval \
  -t natural-rag-lightrag engines/lightrag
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
  генерации ответа.
- `POST /v1/answer` принимает `params: {"query_mode":"hybrid","debug":false}`.
  Доступны `naive`, `local`, `global`, `hybrid` и `mix`. С пустыми
  `params` используется `QUERY_MODE`, по умолчанию `naive`. При `debug=true`
  ответ содержит доступный retrieval-контекст и длительность генерации;
  общий клиент сохраняет объект в поле `extra` файла `answers/<i>.json`.

Для повторного использования запустите контейнер с тем же томом и теми
же настройками моделей, `QUERY_MODE` и `LLM_CACHE`.
Вызовите `python -m natural_rag_evals infer` с URL сервера, тем же датасетом
и нужным `--params`. Для нового набора параметров укажите новый
`--answers-dir`. Для пересборки вызовите `python -m natural_rag_evals index`.
Сервер очистит каталог перед сборкой.
Серверный адаптер находится в [`engines/lightrag/serve.py`](serve.py).

Сквозной HTTP-тест проверяет собранный образ на Linux с фиксированными
ответами моделей. Запустите из корня репозитория.

```bash
NATURAL_RAG_LIGHTRAG_IMAGE=natural-rag-lightrag \
  python -m unittest discover -s tests/integration -p test_lightrag_api.py
```

## Альтернативные режимы ретрива

Конфиги `lightrag_local`, `lightrag_global` и `lightrag_mix` используют
готовый индекс `lightrag_hybrid` того же датасета и отличаются режимом поиска.
Внутренний LLM-кэш отключён для работы с индексом в режиме read-only.

```bash
runs/all_experiments.sh lightrag_local bl_medium
runs/all_experiments.sh lightrag_global bl_medium
runs/all_experiments.sh lightrag_mix bl_medium
```

Конфиг `lightrag_mix_rerank` дополнительно подключает Qwen3-Reranker-0.6B
через `--native-rerank-model`. LightRAG ранжирует объединённые текстовые
чанки графового и векторного ретрива перед формированием контекста ответа.

```bash
runs/all_experiments.sh lightrag_mix_rerank bl_medium
```

## Инференс с llms.txt

Конфиг `lightrag_hybrid_llms` использует готовые индексы `lightrag_hybrid` и `llms`
одного датасета. Флаг `--guide-dir /llms` добавляет содержимое `llms.txt`
к описанию корпуса в промпте генерации ответа. Внутренний LLM-кэш отключён
для работы с индексом в режиме read-only.

```bash
runs/all_experiments.sh lightrag_hybrid_llms bl_medium
```

## Инференс с комбинированным ретривом

Конфиг `lightrag_hybrid_comb` использует четыре готовых индекса одного датасета
(`plain`, `dense_512`, `bm25`, `lightrag_hybrid`). Для исходного вопроса выполняется
dense и BM25-поиск с RRF, затем Qwen3-Reranker-0.6B ранжирует до 30 кандидатов.
Лучшие 10 пассажей с путями файлов из plain-индекса добавляются в
`QueryParam.user_prompt` вместе с описанием корпуса. LightRAG выполняет
свой поиск в режиме hybrid и генерирует ответ. Пассажи сохраняются
в `extra.context` ответа.

```bash
runs/all_experiments.sh lightrag_hybrid_comb bl_medium
```

## Индексация с ROC

Конфиг `lightrag_hybrid_roc` использует готовые индексы `llms` и `roc` того же
датасета. При `POST /v1/index` флаг `--roc-dir /roc` добавляет к переданным
документам все саммари из каталога ROC. Файл `llms.txt` из `/llms`
сохраняется в новом индексе и используется при генерации ответа.
После сборки собственный индекс содержит всё необходимое для инференса.

```bash
runs/all_experiments.sh lightrag_hybrid_roc bl_medium
```

## Проверка перенесённого индекса

```bash
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/bl_tiny/lightrag_hybrid/index \
  --make-dirs

# Полный probe требует живой embedder и LLM
PYTHONPATH=. engines/lightrag/.venv/bin/python engines/lightrag/analysis/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --index-dir generated/bl_tiny/lightrag_hybrid/index \
  --probe
```

Offline-проверка ищет `graph_chunk_entity_relation.graphml`, `vdb_entities.json`,
`vdb_relationships.json` и `vdb_chunks.json`.

## Визуализация графа эксперимента

`analysis/render_graph.py` читает `index/graph_chunk_entity_relation.graphml`
и строит SVG с силовой укладкой Graphviz (`sfdp`). Размер узла зависит от
числа соседей, подписи видны у самых связных узлов. При наведении доступны
названия всех сущностей и ключевые слова отношений.

Для запуска нужны NetworkX (входит в зависимости окружения LightRAG) и Graphviz.

```bash
sudo apt-get install graphviz
engines/lightrag/.venv/bin/python engines/lightrag/analysis/render_graph.py \
  --index-dir generated/bl_medium/lightrag_hybrid/index
```

Результат сохраняется в `graph.svg` рядом с `index/`. Параметр `--output`
задаёт другой путь, `--labels` управляет числом подписей (по умолчанию 30).
