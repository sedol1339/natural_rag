# RAGU

Основной GraphRAG-движок проекта. Здесь находятся адаптер
`ragu_pipelines.py`, канонический раннер `ragu_run.py`, BL-оценка,
проверка готового индекса, decision-model и локальные/кластерные утилиты.

Все команды запускаются из корня репозитория.

## HTTP-сервер

Из корня репозитория соберите образ и запустите сервер с пустым каталогом
индекса. В `.env.ragu` задайте `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `EMBED_BASE_URL`,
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
"${client[@]}" evaluate "${data[@]}" --no-judge
```

| Операция | Параметры `--params` |
|---|---|
| `index` | `simple_chunk_size` (2048), `simple_chunk_overlap` (0), `use_llm_summarization` (`true`). Используется простой чанкер. |
| `infer` | `query_engine` (`local`, `query_plan`, `naive`, `decision`, `query_plan_decision`), `qa_top_k`, `context_budget`, `short_answers`, `always_answer`, `reason_first`, `save_context`. Для графовых режимов доступны `use_chunks` и `use_summary`. |
| `infer` с decision | `decision_options` с полями `DecisionParams`, например `select_hops` или `select_threshold`, и `decision_constraint`, `decision_prompt`, `decision_stub`. Для контроля по косинусу передайте `"decision_stub":"cosine"`. |

Сборка возвращает `index_seconds` и сохраняет его в манифесте. Клиент по
умолчанию записывает `<i>.context.json` с контекстом, `context_tokens`,
`answer_seconds`, метриками retrieval и `raw_answer` при `reason_first`.
Для replay нужны также записанные вероятности decision-модели. Пример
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

Dev-ветка передаёт retrieval options через `EngineParams`, а не через
`top_k`/`use_chunks`. `RAGUPipeline` определяет установленный интерфейс, поэтому
CLI одинаков. `--no-use-chunks` доходит до движка, а `--short-answers` выдаёт
ошибку на сборке без `update_prompt()` вместо молчаливого длинного ответа.
Если в логе есть предупреждение `no EngineParams subclass was found`, поиск
использует параметры по умолчанию движка и игнорирует заданные `--retrieval-top-k`
и `--qa-top-k`.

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

## Быстрый запуск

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

Общие аргументы (`--dataset-path`, `--output-dir`, `--build-index`, `--answer`,
`--force`, `--index-model`, `--short-answers`, limits и endpoint-настройки)
описаны в [общей инструкции](../../natural_rag_evals/README.md).

## RAGU-specific arguments

| Argument | Env | Default | Description |
|---|---|---|---|
| `--builder-model-name` | `BUILDER_MODEL_NAME` / `LLM_MODEL` | `mistralai/mistral-medium-3` | LLM для индексации |
| `--assistant-model-name` | `ASSISTANT_MODEL_NAME` / `LLM_MODEL` | builder | LLM для ответов |
| `--embedding-model-name` | `EMBEDDING_MODEL_NAME` / `EMBED_MODEL` | `emb-qwen/qwen3-embedding-8b` | Embedding model |
| `--embedding-dim` | `EMBEDDING_DIM` | `4096` | Размерность эмбеддинга |
| `--embed-batch-size` | `EMBED_BATCH_SIZE` | `32` | Текстов на embedding-запрос |
| `--retrieval-top-k` | `RETRIEVAL_TOP_K` | `20` | Сущностей для контекста |
| `--qa-top-k` | `QA_TOP_K` | `20` | Сущностей для генерации |
| `--query-engine` | `QUERY_ENGINE` | `local` | `local`, `query_plan`, `naive`, `decision`, `query_plan_decision` |
| `--chunker` | `CHUNKER` | `simple` | `simple` или `smart` |
| `--use-chunks` / `--no-use-chunks` | `USE_CHUNKS` | on | Использовать текстовые чанки |
| `--use-summary` / `--no-use-summary` | `USE_SUMMARY` | off | Использовать community summaries |
| `--simple-chunk-size` | `SIMPLE_CHUNK_SIZE` | `2048` | Размер simple chunk в символах |
| `--simple-chunk-overlap` | `SIMPLE_CHUNK_OVERLAP` | `0` | Перекрытие чанков |
| `--max-completion-tokens` | `MAX_COMPLETION_TOKENS` | `16384` | Лимит токенов ответа |
| `--openai-rate-min-delay` | `OPENAI_RATE_MIN_DELAY` | `2` | Минимальная пауза между запросами, с |
| `--openai-rate-max-simultaneous` | `OPENAI_RATE_MAX_SIMULTANEOUS` | `10` | Максимум одновременных запросов |
| `--llm-cache` | `LLM_CACHE` | `tmp/llm_cache` | Каталог кэша ответов |
| `--tokenizer-backend` | `TOKENIZER_BACKEND` | `tiktoken` | Tokenizer backend |
| `--tokenizer-llm-name` | `TOKENIZER_LLM_NAME` | `gpt-4o` | Модель токенизатора LLM |
| `--tokenizer-embedder-name` | `TOKENIZER_EMBEDDER_NAME` | `gpt-4o` | Модель токенизатора эмбеддера |
| `--index-dir` | `INDEX_DIR` | — | Общий индекс для нескольких вариантов ответов |
| `--save-context` / `--no-save-context` | `SAVE_CONTEXT` | off | Сохранять `<i>.context.json`, retrieval metrics и timing |
| `--context-budget` | `CONTEXT_BUDGET` | engine default | Лимит контекста в токенах |
| `--always-answer` / `--no-always-answer` | `ALWAYS_ANSWER` | off | Запретить «I don't know» в terse prompt |
| `--reason-first` / `--no-reason-first` | `REASON_FIRST` | off | Короткий Thought перед финальным Answer |
| `--decision-model-name` | `DECISION_MODEL_NAME` | — | Модель однотокенового отбора; обязательна для decision engines |
| `--decision-constraint` | `DECISION_CONSTRAINT` | `none` | `none`, `logit_bias` или `allowed_token_ids` |
| `--decision-policy`, `--decision-seeds`, `--decision-state`, `--decision-next-query`, `--decision-stop`, `--decision-context-order` | — | RAGU defaults | Стратегии `DecisionParams`; неподдержанные значения вызывают `NotImplementedError` |
| `--decision-max-context-tokens`, `--decision-max-decisions`, `--decision-min-probability` | — | — | Зарезервированные бюджеты `DecisionParams`; пока не реализованы |
| `--select-pool-entities/relations/chunks`, `--select-threshold`, `--select-floor` | — | RAGU defaults | Пулы и правила отбора |
| `--select-hops` | — | `1` | Хопы от сохранённых отношений |
| `--select-keep-seed-context` / `--no-select-keep-seed-context` | — | off | Сохранить исходный seed context и добавить выбранные хопы |

`--decision-*` и `--select-*` разрешены только с decision engines. Для MuSiQue
лучшая проверенная конфигурация:

```text
--short-answers --always-answer --query-engine decision \
--decision-model-name gpt-4o-mini --select-hops 2 --select-pool-chunks 30
```

Воспроизведение и сравнения — в [local/README.md](local/README.md). Старые
`--selector`, `--select-top-*` и `--ppr-*` удалены; для старых прогонов нужны
коммит `14bbcd8` этого репозитория и `7662b7e` форка RAGU.

## Query engines

- `local`: одностадийный retrieval и ответ.
- `query_plan`: декомпозиция сложного вопроса в DAG подзапросов, топологическое
  выполнение и финальный ответ; без декомпозиции используется базовый engine.
- `naive`: векторный RAG по чанкам того же RAGU-индекса, без обхода графа.
- `decision`: однотокеновый отбор сущностей, отношений и чанков и необязательный
  обход дальше по сохранённым отношениям; требует `--decision-model-name`.
- `query_plan_decision`: `query_plan` поверх `decision`, отдельный отбор для
  каждого подзапроса.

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

## BL checklist evaluation

```bash
python engines/ragu/evaluate_bl.py \
  --dataset-name bl_medium \
  --answers-dir generated/ragu_bl_medium/bl_medium/answers
```

Общие EM/F1, LLM judge и GraphRAG-Benchmark описаны в
[natural_rag_evals/README.md](../../natural_rag_evals/README.md).

## Cluster runs

`engines/ragu/cluster/run_universal_ragu.sh` поднимает отдельные vLLM для LLM и
эмбеддера, строит индекс и отвечает:

```bash
DATASET_NAME=bioasq SHORT_ANSWERS=1 \
  sbatch engines/ragu/cluster/run_universal_ragu.sh

DATASET_NAME=musique SHORT_ANSWERS=1 \
  sbatch engines/ragu/cluster/run_universal_ragu.sh
```

`DO_INDEX=0` пропускает индексацию, `DO_ANSWER=0` строит только граф,
`LIMIT_DOCS`/`LIMIT_QUESTIONS` ограничивают smoke. Модели, окружение и модельные
имена задаются через `BIG_LLM_MODEL`, `BIG_LLM_NAME`, `EMBED_MODEL`,
`EMBED_MODEL_NAME`, `CONDA_ENV`. `RUN_ID` по умолчанию —
`ragu_<dataset>_<model>`.

Дополнительные сценарии:

| Путь | Назначение |
|---|---|
| `cluster/graphbench_ragu.sh` | GraphRAG-Bench |
| `cluster/oracle_reader.sbatch` | Oracle reader |
| `cluster/judge_oracle.sh` | Оценка oracle |
| `cluster/judge_variants.sh` | Оценка вариантов |

Перед запуском создайте `logs/`: SLURM открывает `#SBATCH --output/--error` до
старта сценария и без каталога job падает мгновенно. На вычислительных узлах нет
интернета; модели и кэши должны быть локальными. Общая настройка кластера —
в [Wikontic cluster guide](../wikontic/cluster/README.md#настройка-кластера).
