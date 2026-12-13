# RAGU

GraphRAG-движок с HTTP-сервером и CLI для работы с готовыми индексами.

Все команды запускаются из корня репозитория.

## HTTP-сервер

Соберите образ и запустите сервер с пустым каталогом
индекса. HTTP принимает корпус одним запросом до 16 МиБ. В `.env.ragu` задайте `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `EMBED_BASE_URL`,
`BUILDER_MODEL_NAME`, `ASSISTANT_MODEL_NAME`, `EMBEDDING_MODEL_NAME` и
`EMBEDDING_DIM`. Опциональный `DECISION_MODEL_NAME` использует тот же LLM endpoint
и требует поддержки `logprobs` у провайдера. Адреса должны быть доступны из контейнера.

```bash
docker build -t natural-rag-ragu engines/ragu
mkdir -p "$PWD/generated/ragu-http-index"
docker run --rm --env-file .env.ragu -p 127.0.0.1:8080:8080 \
  -v "$PWD/generated/ragu-http-index:/index" natural-rag-ragu
```

Без Docker установите отдельное окружение с Python 3.12 и запустите тот же
сервер с теми же переменными окружения. `LLM_CACHE` и `LLM_DEBUG_CACHE`, если
заданы, должны указывать за пределы каталога индекса.

```bash
uv sync --project engines/ragu --locked --no-dev
engines/ragu/.venv/bin/python engines/ragu/serve.py --index-dir generated/ragu-http-index
```

```bash
curl -fsS http://127.0.0.1:8080/v1/health
```

`GET /v1/health` возвращает `empty` перед сборкой и `ready` с постоянным ID
после сборки. При перезапуске с тем же каталогом ID сохраняется. Существующий
CLI-индекс можно проверить через `check_index_ready.py --probe` и открывать
через `ragu_run.py --no-build-index`. Для HTTP создайте новый каталог с манифестом.
Файлы индекса HTTP хранятся в его подкаталоге `storage/`, который можно передать
через `--index-dir` в старый CLI или в `local/replay_decisions.py`.

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path tests/fixtures/demo --output-dir generated/ragu-http-run)
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" \
  --params '{"query_engine":"decision","short_answers":true,"decision_options":{"select_hops":1}}'
"${client[@]}" evaluate "${data[@]}"
```

| Операция | Параметры `--params` |
|---|---|
| `POST /v1/index` | `simple_chunk_size` (2048), `simple_chunk_overlap` (0), `use_llm_summarization` (`true`). Используется простой чанкер. |
| `POST /v1/answer` | `query_engine` (`local`, `query_plan`, `naive`, `decision`, `query_plan_decision`), `qa_top_k`, `context_budget`, `short_answers`, `always_answer`, `reason_first`, `save_context`, `debug`. Для графовых режимов доступны `use_chunks` и `use_summary`. |
| `POST /v1/answer` с decision | `decision_options` с полями `DecisionParams`, например `select_hops` или `select_threshold`, и `decision_constraint`, `decision_prompt`, `decision_stub`. Для контроля по косинусу передайте `"decision_stub":"cosine"`. |

Сборка возвращает `index_seconds` и сохраняет его в манифесте. Клиент по
умолчанию записывает `<i>.context.json` с контекстом, `context_tokens`,
`answer_seconds`, метриками retrieval и `raw_answer` при `reason_first`.
При `debug=true` те же фрагменты, метрики и длительность дополнительно пишутся
в `<i>.debug.json`, даже если `save_context=false`; формат контекста RAGU не
меняется. Для replay нужны также записанные вероятности decision-модели. Пример
сквозной проверки с фиксированным провайдером есть в
[тесте RAGU HTTP](../../tests/integration/test_ragu_api.py).

## Installing RAGU

Установите CLI в отдельное активированное окружение:

```bash
pip install -e . -r engines/ragu/requirements-cli.txt
```

Dev-ветка и релиз предоставляют один пакет `ragu` и взаимоисключающие:
устанавливайте только один вариант в окружение.

```bash
# Dev-ветка RaguTeam/RAGU вместо релиза
pip install -e . "openai>=2.21.0,<3" "httpx[socks]" \
  "graph-ragu @ git+https://github.com/RaguTeam/RAGU.git@dev"
```

Если в логе есть предупреждение `no EngineParams subclass was found`,
движок использует свои параметры поиска по умолчанию. Проверьте версию RAGU,
если `--retrieval-top-k` или `--qa-top-k` не применяются.

Decision engines и флаги `--decision-*`/`--select-*` требуют `ragu.decision` и
`DecisionSearchEngine` из ветки форка:

```bash
pip install -e . "openai>=2.21.0,<3" "httpx[socks]" \
  "graph-ragu @ git+https://github.com/XieN-N/RAGU.git@feature/decision-model"
```

Без decision-флагов эта сборка отвечает как dev RAGU. На сборке без нужной
функции адаптер останавливается с ошибкой, а не запускает полный контекст.

`openai>=3` несовместим с релизным и dev RAGU из-за обращения к удалённому
`openai._utils._logs.httpx_logger`; сохраняйте пин `openai>=2.21.0,<3`.

## CLI для существующего индекса

```bash
export OPENAI_BASE_URL="https://api.vsellm.ru/v1"
export EMBED_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="your-key"
export LLM_MODEL="qwen/qwen3-vl-8b-instruct"
export EMBED_MODEL="/data"
export EMBEDDING_DIM="768"

python engines/ragu/ragu_run.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/ragu_bl_tiny \
  --no-build-index --answer --force \
  --query-engine query_plan \
  --embed-batch-size 32
```

Общие аргументы CLI: `--dataset-path`, `--output-dir`, `--build-index`,
`--answer`, `--force`, `--index-model`, `--short-answers`, limits и
endpoint-настройки. Полный список выводит `ragu_run.py --help`.

## Параметры CLI

| Задача | Пример флагов |
|---|---|
| Ответ по графу | `--query-engine local --qa-top-k 20` |
| Декомпозиция вопроса | `--query-engine query_plan` |
| Векторный поиск по чанкам индекса | `--query-engine naive` |
| Однотокеновый отбор контекста | `--query-engine decision --decision-model-name gpt-4o-mini --select-hops 2 --select-pool-chunks 30` |
| Отбор для каждого подзапроса | `--query-engine query_plan_decision --decision-model-name gpt-4o-mini` |
| Ограничение контекста и сохранение контекстов | `--context-budget 800 --save-context` |
| Сборка с простым чанкером | `--chunker simple --simple-chunk-size 2048 --simple-chunk-overlap 0` |

Флаги `--decision-*` и `--select-*` требуют decision engine. Бюджеты
`--decision-max-context-tokens`, `--decision-max-decisions` и
`--decision-min-probability` пока не реализованы. Для MuSiQue проверен
вариант `decision` из таблицы с `--short-answers --always-answer`.
[Команды воспроизведения и результаты](local/README.md).

```bash
python engines/ragu/ragu_run.py --help
```

## Короткие ответы

Для bioasq, musique и 2wikimultihopqa длинные ответы занижают lexical metrics.
`--short-answers` запрашивает сущность/число/дату или короткий `;`-список.
`--always-answer` убирает разрешение на отказ; `--reason-first` добавляет Thought,
но в `<i>.txt` сохраняется только финальный Answer, а полный текст попадает в
`raw_answer` в `<i>.context.json`.

## Проверка готового индекса

```bash
# Создать model-scoped каталоги и проверить обязательные файлы
python engines/ragu/check_index_ready.py \
  --dataset-path datasets/bioasq \
  --output-dir generated/ragu_bioasq \
  --index-model gpt-oss-20b \
  --make-dirs

# Полный probe: загрузить индекс и ответить на вопрос 0
python engines/ragu/check_index_ready.py \
  --dataset-path datasets/bioasq \
  --output-dir generated/ragu_bioasq \
  --index-model gpt-oss-20b \
  --probe
```

Offline-проверка требует `knowledge_graph.gml`, `vdb_*.json`, `kv_chunks.json` и
сверяет сохранённый `embedding_dim` с answer-time эмбеддером. `--probe` требует
живой embedder и LLM и подтверждает, что граф загружается без переиндексации.

## Оценка ответов

Для BL и других датасетов используйте общую команду
[`python -m natural_rag_evals evaluate`](../../natural_rag_evals/README.md).
Для разбора рубрик в дашборде запустите
`python engines/ragu/ragu_dash.py --dataset-path datasets/bl_medium --run-dir generated/ragu_bl_medium/bl_medium`.

Для запуска на Slurm см. [RAGU на Каскаде](../../cascade/README.md#ragu).
