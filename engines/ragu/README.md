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
docker build --build-context rest_api_rag=./rest_api_rag -t natural-rag-ragu engines/ragu
mkdir -p "$PWD/generated/ragu-http-index"
docker run --rm --env-file .env.ragu -p 127.0.0.1:8080:8080 \
  -v "$PWD/generated/ragu-http-index:/index" natural-rag-ragu
```

Без Docker установите отдельное окружение с Python 3.12 и запустите тот же
сервер с теми же переменными окружения. `LLM_CACHE` и `LLM_DEBUG_CACHE`, если
заданы, должны указывать за пределы каталога индекса.

```bash
uv sync --project engines/ragu --locked --no-dev
PYTHONPATH=. engines/ragu/.venv/bin/python engines/ragu/serve.py --index-dir generated/ragu-http-index
```

```bash
curl -fsS http://127.0.0.1:8080/v1/health
```

`GET /v1/health` возвращает `empty` перед сборкой и `ready` с постоянным ID
после сборки. При перезапуске с тем же каталогом ID сохраняется. Существующий
CLI-индекс можно проверить через `analysis/check_index_ready.py --probe` и открывать
через `ragu_run.py --no-build-index`. Для HTTP создайте новый каталог с манифестом.
Файлы индекса HTTP хранятся в его подкаталоге `storage/`, который можно передать
через `--index-dir` в старый CLI или в `analysis/replay_decisions.py`.

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path tests/fixtures/demo)
answers=generated/ragu-http-run/demo/answers
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" \
  --params '{"query_engine":"decision","decision_options":{"select_hops":1}}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/ragu-http-run/demo/eval_results.json
```

| Операция | Параметры `--params` |
|---|---|
| `POST /v1/index` | `simple_chunk_size` (2048), `simple_chunk_overlap` (0), `use_llm_summarization` (`true`). Используется простой чанкер. |
| `POST /v1/answer` | `query_engine` (`local`, `query_plan`, `naive`, `decision`, `query_plan_decision`), `qa_top_k`, `context_budget`, `always_answer`, `reason_first`, `save_context`, `debug`. Для графовых режимов доступны `use_chunks` и `use_summary`. |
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
  --index-dir generated/ragu_bl_tiny/bl_tiny/index \
  --answers-dir generated/ragu_bl_tiny/bl_tiny/answers \
  --no-build-index --answer --force \
  --query-engine query_plan \
  --embed-batch-size 32
```

Общие аргументы CLI: `--dataset-path`, `--index-dir`, `--answers-dir`,
`--build-index`,
`--answer`, `--force`, limits и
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
`--decision-min-probability` пока не реализованы.
[Диагностика индекса и анализ прогонов](analysis/README.md).

```bash
python engines/ragu/ragu_run.py --help
```

## OpenAI-совместимый эмбеддер на своей машине

Для готового индекса нужен совместимый эмбеддер. Если при сборке
использовался gte-multilingual-base, поднимите его в отдельном окружении. Команды
используют пути Windows.

```bash
python -m venv .venv_embed
.venv_embed/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv_embed/Scripts/python -m pip install "sentence-transformers>=3,<6" "transformers>=4.40,<5"
.venv_embed/Scripts/python engines/ragu/serve_embedder.py --port 8002
```

Первый запуск скачивает около 600 МБ и код модели (`trust_remote_code`).
Для RTX 50xx используйте PyTorch из `whl/cu128`. Перед прогоном проверьте,
что эмбеддер воспроизводит [векторы индекса](analysis/README.md#проверка-эмбеддера).

После проверки передайте раннеру параметры эмбеддера.

```text
--embed-base-url http://127.0.0.1:8002/v1
--embedding-model-name gte-multilingual-base
--embedding-dim 768
```

## Эксперименты с decision model

Для экспериментов нужны готовый индекс, RAGU из ветки
`feature/decision-model` (установка в [Installing RAGU](#installing-ragu))
и сервер эмбеддера.

Варианты используют общий `--index-dir`, отдельные каталоги ответов
`generated/ragu_${DATASET}__<variant>/` и отдельные кэши.

```bash
: "${OPENAI_API_KEY:?Задайте ключ vsellm}"
: "${DATASET:?Укажите имя датасета}"
ragu_python="${PYTHON:-python}"
index_model="${INDEX_MODEL:-gpt-oss-20b}"
answer_model="${ANSWER_MODEL:-gpt-4o-mini}"

common=(
  --dataset-path "datasets/$DATASET"
  --index-dir "generated/ragu_${DATASET}/$DATASET/$index_model/index"
  --no-build-index --answer --save-context --limit-questions 109
  --openai-base-url "${OPENAI_BASE_URL:-https://api.vsellm.ru/v1}"
  --embed-base-url "${EMBED_BASE_URL:-http://127.0.0.1:8002/v1}"
  --builder-model-name "$answer_model" --assistant-model-name "$answer_model"
  --embedding-model-name "${EMBED_MODEL_NAME:-gte-multilingual-base}"
  --embedding-dim "${EMBEDDING_DIM:-768}"
  --openai-rate-min-delay 0 --openai-rate-max-simultaneous 16
)

PYTHONPATH=. "$ragu_python" engines/ragu/ragu_run.py "${common[@]}" \
  --answers-dir "generated/ragu_${DATASET}__base/$DATASET/$index_model/answers" \
  --llm-cache "${LLM_CACHE_ROOT:-tmp/llm_cache}_base" --query-engine local

PYTHONPATH=. "$ragu_python" engines/ragu/ragu_run.py "${common[@]}" \
  --answers-dir "generated/ragu_${DATASET}__dm_h2p30_na/$DATASET/$index_model/answers" \
  --llm-cache "${LLM_CACHE_ROOT:-tmp/llm_cache}_dm_h2p30_na" \
  --always-answer --query-engine decision \
  --decision-model-name gpt-4o-mini \
  --select-hops 2 --select-pool-chunks 30
```

| Вариант | Дополнительные флаги |
|---|---|
| `base` | —, исходный LocalSearch |
| `base_na` | `--always-answer` |
| `base800` | `--context-budget 800` |
| `dm` | `--query-engine decision --decision-model-name gpt-4o-mini` |
| `dm_h2p30` | `dm` + `--select-hops 2 --select-pool-chunks 30` |
| `dm_h2p30_na` | `dm_h2p30` + `--always-answer` |
| `aug_h2` | `dm_h2p30` + `--select-keep-seed-context` |
| `*_r` | Тот же вариант + `--reason-first` |

Повторный запуск пропускает готовые ответы. Увеличение `--limit-questions` продолжает прогон.
`--force` канонического раннера перегенерирует ответы.

Варианты `cosine` (`--selector cosine`) и `ppr_dm`/`ppr_nodm`
(`--ppr-chunks 5`) относятся к старым флагам `LocalSearchEngine`. Для их
воспроизведения нужны коммит `14bbcd8` этого репозитория и `7662b7e` форка RAGU.

### Оценка

```bash
python -m natural_rag_evals evaluate \
  --dataset-path "datasets/$DATASET" \
  --answers-dir "generated/ragu_${DATASET}__dm_h2p30_na/$DATASET/$index_model/answers" \
  --out "generated/ragu_${DATASET}__dm_h2p30_na/$DATASET/$index_model/eval_results.json"
```

[Проверка переноса решений и диагностика retrieval](analysis/README.md).
[Калибровка decision model через Brier](extensions/README.md).

## Формат ответа

`--always-answer` убирает разрешение на отказ; `--reason-first` добавляет Thought,
но в `<i>.txt` сохраняется только финальный Answer, а полный текст попадает в
`raw_answer` в `<i>.context.json`.

## Оценка ответов

Для BL и других датасетов используйте общую команду
[`python -m natural_rag_evals evaluate`](../../natural_rag_evals/README.md).
