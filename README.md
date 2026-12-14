# Natural RAG

Natural RAG сравнивает GraphRAG-движки и безграфовый Baseline на одних и тех же
вопросах. Общий клиент загружает датасет, передаёт документы HTTP-серверу и
сохраняет ответы. Каждый движок запускается в своём контейнере или Python-окружении
со своим lock-файлом. Для оценки сохранённых ответов сервер можно выключить.

## Первый прогон без моделей и API-ключей

Команды выполняйте из корня репозитория. Нужны uv, Python 3.12+ и Bash.
В первом терминале установите клиент и запустите [тестовый сервер](engines/demo/serve.py)
с новым каталогом индекса.

```bash
uv sync --locked
PYTHONPATH=. uv run --locked python engines/demo/serve.py --index-dir generated/demo-01/demo/index
```

Во втором терминале запустите [пример](examples/demo.sh). Он вызывает
`python -m natural_rag_evals` с подкомандами `index` и `infer`.

```bash
ANSWERS_DIR=generated/demo-01/demo/answers uv run --locked bash examples/demo.sh
```

Демо-сервер находит название документа в вопросе и возвращает его текст.
Остановите сервер через Ctrl+C. В `generated/demo-01/demo/` останутся индекс,
настройки прогона `answers/run.json` и два ответа `answers/0.txt` и `answers/1.txt`.
Для оценки сохранённых ответов настройте [LLM-судью](natural_rag_evals/README.md).

## Запуск на своём датасете

Выберите [бенчмарк](natural_rag/benchmarks.py) командой
`uv run --locked python -m natural_rag.benchmarks` или подготовьте YAML-каталог
по образцу [bl_tiny](datasets/bl_tiny) с `corpus_info.yaml`, `questions.yaml` и
`docs/`. Запустите сервер по инструкции движка. В [примере клиента](examples/demo.sh)
замените путь к датасету, URL и каталог результатов. Передавайте параметры
каждой операции отдельно через `--params` в формате JSON. Для больших объектов
используйте `--params-file`; `infer --question-params` принимает JSON с
переопределениями по исходным номерам вопросов. Ключи задавайте на сервере,
параметры и отпечаток per-question настроек попадут в `run.json`.

| Сборка и запуск | Особенности |
|---|---|
| [LightRAG](engines/lightrag/README.md) | [Docker-пример](examples/lightrag.sh) с гибридным поиском |
| [FastGraphRAG](engines/fast_graphrag/README.md) | Отдельный адрес эмбеддера через `EMBED_BASE_URL` |
| [HippoRAG](engines/hipporag/README.md) | Имя модели эмбеддингов должно содержать `text-embedding` |
| [NanoGraphRAG](engines/nano_graphrag/README.md) | Размерность эмбеддингов задаёт `EMBEDDING_DIM` |
| [RAGU](engines/ragu/README.md) | [Эксперименты с decision model](engines/ragu/local/README.md) |
| [Baseline](engines/baseline/README.md) | Поиск по дереву, число записей задаёт `top_k` |
| [Wikontic](engines/wikontic/README.md) | HTTP для графа на весь корпус, [проверка вывезенного индекса](engines/wikontic/local/README.md) |

При сборке нативных зависимостей из исходников на Ubuntu/Debian могут
понадобиться `build-essential` и `python3-dev`, для GPU-сборок PyTorch — CUDA toolkit.

- **Новый индекс.** Задайте пустой каталог при старте сервера (в Docker
  смонтируйте его в `/index`). Для небольшого прогона укажите одинаковый
  `--limit-docs` у `index` и `infer`, а у `infer` ещё и `--limit-questions`.
- **Готовый индекс.** Откройте прежний каталог и пропустите `index`.
  Повторный `infer` с теми же настройками допишет пропущенные ответы.
  Для других параметров выберите новый `--answers-dir`.
- **Результаты.** `infer` пишет ответы и `run.json` в каталог
  `--answers-dir`. Передайте этот же каталог при [оценке](natural_rag_evals/README.md)
  и задайте путь для отчёта через `--out`. Номера файлов соответствуют
  позициям вопросов с нуля.

## Как подключить свой сервер

Укажите базовый адрес без `/v1` в `--url`. [Клиент](rest_api_rag/client.py)
ожидает три операции с JSON. Один сервер обслуживает один индекс.
Для адаптера на Python можно унаследовать [EngineServer](rest_api_rag/server.py)
и реализовать `health()`, `build(request)` и `answer(request)`.
Пример адаптера есть в [демо](engines/demo/serve.py).

| Запрос | Тело запроса | Успешный ответ |
|---|---|---|
| `GET /v1/health` | — | `engine`, `state` (`empty` или `ready`). Для `ready` также `index_id`, `engine_version`, `params` индексации и `corpus_fingerprint` |
| `POST /v1/index` | `documents` (массив объектов с `id`, `title`, `text`, `metadata`) и объект `params` | Строка `index_id`, число документов `count` и время сборки корпуса `index_seconds` |
| `POST /v1/answer` | `index_id`, текст `question` без эталонов и объект `params` | Строка `answer`, опционально список фрагментов `context` и объект `debug` |

`index_seconds` измеряется на сервере вокруг вызова сборки индекса. Транспорт,
инициализация движка, отдельные проверки и публикация готового индекса
выполняются за границами этого замера. Клиент также принимает ответы старых
серверов без поля `index_seconds`.

Wikontic принимает `--params '{"document_timings": true}'` в команде `index`.
В ответ добавляется массив `document_timings` с полями `doc_id`, `chars`,
`seconds` и `ok` для каждой попытки индексации документа. `ok` означает, что
вызов индексации документа завершился без исключения.

При сборке сохраните уникальный ID и SHA-256 массива документов в исходном
порядке (см. [fingerprint](natural_rag_evals/__main__.py)). После рестарта
верните те же значения. Клиент сверяет корпус перед инференсом. Сервер отклоняет
чужой ID и повторную сборку с HTTP 409, неизвестные параметры с HTTP 400.
В теле ошибки верните `{"error":"описание"}`. Если сервер поддерживает
`params.debug=true`, он может вернуть доступные ID документов, фрагменты, скоры
и тайминги в объекте `debug`; клиент атомарно сохраняет его отдельно в
`answers/<i>.debug.json`. Примеры запросов и проверок есть в
[тестах API](tests/smoke/test_demo_api.py).

## Дополнительные инструменты

- [Оценка, отчёты и подготовка данных](natural_rag_evals/README.md).
  Для судьи и ноутбуков используйте `uv sync --locked --extra NAME` с `judge`
  или `notebooks`.
- Дашборд рубрик запускается через `uv run --locked --extra dashboard python engines/ragu/ragu_dash.py --dataset-path datasets/bl --report generated/ragu_bl/metrics/eval_results.json`.
- Для проверки без моделей запустите `uv run --locked python -m unittest discover -s tests/smoke`.
