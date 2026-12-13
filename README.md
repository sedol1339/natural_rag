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
uv run --locked python engines/demo/serve.py --index-dir generated/demo-01/demo/index
```

Во втором терминале запустите [пример](examples/demo.sh). Он вызывает
`python -m natural_rag_evals` с подкомандами `index`, `infer` и `evaluate`.

```bash
uv run --locked bash examples/demo.sh
```

Ожидайте два ответа, ноль пропусков и EM = F1 = 1.0. Заглушка находит название
документа в вопросе и возвращает его текст. Остановите сервер через Ctrl+C.
В `generated/demo-01/demo/` останутся индекс сервера, настройки прогона
`run.json`, ответы `answers/0.txt`, `answers/1.txt` и оценка `eval_results.json`.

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
| [Wikontic](engines/wikontic/README.md) | HTTP для `corpus` и [per_sample](examples/wikontic_per_sample.sh), [проверка вывезенного индекса](engines/wikontic/local/README.md) |

При сборке нативных зависимостей из исходников на Ubuntu/Debian могут
понадобиться `build-essential` и `python3-dev`, для GPU-сборок PyTorch — CUDA toolkit.

- **Новый индекс.** Задайте пустой каталог при старте сервера (в Docker
  смонтируйте его в `/index`). Для небольшого прогона укажите одинаковый
  `--limit-docs` у `index` и `infer`, а у `infer` ещё и `--limit-questions`.
- **Готовый индекс.** Откройте прежний каталог и пропустите `index`.
  Повторный `infer` с теми же настройками допишет пропущенные ответы.
  Для других параметров выберите новый `--output-dir`.
- **Результаты.** Клиент пишет в `<output-dir>/<dataset>/[<index-model>/]`.
  Метка `--index-model` влияет только на локальный путь. Передайте её и при
  [оценке](natural_rag_evals/README.md). Сохраняйте порядок вопросов, номера
  файлов соответствуют их позициям с нуля.

## Как подключить свой сервер

Укажите базовый адрес без `/v1` в `--url`. [Клиент](natural_rag_evals/engine_api.py)
ожидает три операции с JSON. Один сервер обслуживает один индекс.

| Запрос | Тело запроса | Успешный ответ |
|---|---|---|
| `GET /v1/health` | — | `engine`, `state` (`empty` или `ready`). Для `ready` также `index_id`, `engine_version`, `params` индексации и `corpus_fingerprint` |
| `POST /v1/index` | `documents` (массив объектов с `id`, `title`, `text`, `metadata`) и объект `params` | Строка `index_id` и число документов `count` |
| `POST /v1/answer` | `index_id`, текст `question` без эталонов и объект `params` | Строка `answer`, опционально список фрагментов `context` и объект `debug` |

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
  Для судьи, ноутбуков и внешних бенчмарков используйте
  `uv sync --locked --extra NAME` с `judge`, `notebooks` или `benchmarks`.
- Дашборд запускается через `uv run --locked --extra dashboard python natural_rag/dashboard.py`.
- [Каскад](cascade/README.md) описывает запуск через Slurm без Docker.
- Для проверки без моделей запустите `uv run --locked python scripts/validate_repo.py --skip-loaders`
  и `uv run --locked python -m unittest discover -s tests/smoke`.
  Команды старых CLI покажет `uv run --locked python examples/legacy_smoke.py --dry-run`.
  Без `--dry-run` скрипт запускает движки. Для выбора используйте `--scripts` и `--python`.
