# RAGU

GraphRAG-движок с HTTP-сервером. Датасеты прогоняются через `python -m natural_rag_evals`.

Все команды запускаются из корня репозитория.

## HTTP-сервер

Соберите образ и запустите сервер с пустым каталогом
индекса. HTTP принимает корпус одним запросом до 16 МиБ. В `.env.ragu` задайте `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `EMBED_BASE_URL`,
`BUILDER_MODEL_NAME`, `ASSISTANT_MODEL_NAME`, `EMBEDDING_MODEL_NAME` и
`EMBEDDING_DIM`. Опциональный `DECISION_MODEL_NAME` использует тот же LLM endpoint
и требует поддержки `logprobs` у провайдера. Адреса должны быть доступны из контейнера.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-ragu engines/ragu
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
после сборки. При перезапуске с тем же каталогом ID сохраняется. Если индекс
был создан старым CLI без HTTP-манифеста, соберите его заново командой
`natural_rag_evals index` на сервере с новым пустым каталогом. Файлы индекса
HTTP хранятся в подкаталоге `storage/`. Этот путь можно передать в
`analysis/replay_decisions.py` через `--index-dir`.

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

## OpenAI-совместимый эмбеддер на своей машине

Для готового индекса нужен совместимый эмбеддер. Если при сборке
использовался gte-multilingual-base, поднимите его в отдельном окружении. Команды
используют пути Windows.

```bash
python -m venv .venv_embed
.venv_embed/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv_embed/Scripts/python -m pip install "sentence-transformers>=3,<6" "transformers>=4.40,<5"
.venv_embed/Scripts/python natural_rag_evals/serve_local_models/serve_embedder.py --port 8002
```

Первый запуск скачивает около 600 МБ и код модели (`trust_remote_code`).
Для RTX 50xx используйте PyTorch из `whl/cu128`. Перед прогоном проверьте,
что эмбеддер воспроизводит [векторы индекса](analysis/README.md#проверка-эмбеддера).

После проверки передайте серверу параметры эмбеддера.

```text
--embed-base-url http://127.0.0.1:8002/v1
--embedding-model-name gte-multilingual-base
--embedding-dim 768
```

## Эксперименты с decision model

Запустите сервер с `DECISION_MODEL_NAME=gpt-4o-mini` и проиндексируйте датасет
по инструкции выше. Варианты используют один HTTP-индекс и отдельные каталоги
ответов.

```bash
dataset=datasets/bl_tiny
api=(--url http://127.0.0.1:8080)
output=generated/ragu-http-run/bl_tiny
common=(--dataset-path "$dataset" "${api[@]}" --limit-questions 109)

python -m natural_rag_evals infer "${common[@]}" \
  --answers-dir "$output/base/answers" \
  --params '{"query_engine":"local"}'

python -m natural_rag_evals infer "${common[@]}" \
  --answers-dir "$output/dm_h2p30_na/answers" \
  --params '{"always_answer":true,"query_engine":"decision","decision_options":{"select_hops":2,"select_pool_chunks":30}}'

python -m natural_rag_evals evaluate --dataset-path "$dataset" \
  --answers-dir "$output/dm_h2p30_na/answers" \
  --out "$output/dm_h2p30_na/eval_results.json"
```

| Вариант | Параметры запроса |
|---|---|
| `base` | `query_engine: local` |
| `base_na` | `base` с `always_answer: true` |
| `base800` | `base` с `context_budget: 800` |
| `dm` | `query_engine: decision` |
| `dm_h2p30` | `dm` с `select_hops: 2` и `select_pool_chunks: 30` в `decision_options` |
| `dm_h2p30_na` | `dm_h2p30` с `always_answer: true` |
| `aug_h2` | `dm_h2p30` с `select_keep_seed_context: true` в `decision_options` |
| `*_r` | Тот же вариант с `reason_first: true` |

Повторный `infer` пропускает готовые ответы. Для повторной генерации задайте
новый `--answers-dir`.

Варианты `cosine` (`--selector cosine`) и `ppr_dm`/`ppr_nodm`
(`--ppr-chunks 5`) относятся к старым флагам `LocalSearchEngine`. Для их
воспроизведения нужны коммит `14bbcd8` этого репозитория и `7662b7e` форка RAGU.

[Проверка переноса решений и диагностика retrieval](analysis/README.md).
[Калибровка decision model через Brier](extensions/README.md).

## Прогоны BL

| Скрипт | Источник | Построение графа и ответы | Эмбеддер |
|---|---|---|---|
| [local.sh](../../examples/ragu/local.sh) | `main:runs/test_all.py`, smoke на `bl_tiny` | `qwen/qwen3-vl-8b-instruct` | `/data`, 768 |
| [query_plan.sh](../../examples/ragu/query_plan.sh) | `main:README.md`, ответы на `bl_tiny` по готовому индексу | `qwen/qwen3-vl-8b-instruct` | `/data`, 768 |
| [gigachat_query_plan.sh](../../examples/ragu/gigachat_query_plan.sh) | `4f45f65:cascade/README.md`, команда Slurm для `bl_tiny` | `gigachat-3.1-lightning` | `gte-multilingual-base`, 768 |

Имя `/data` взято из запроса к локальному эмбеддеру. В исходных командах
нет названия checkpoint, который обслуживал этот endpoint. Профиль Slurm
использует два vLLM с путями `/userspace/kms/models/gigachat-3.1-lightning`
и `/userspace/kms/models/gte-multilingual-base`. Slurm передавал генеративной
модели `--max-model-len 32768`, а эмбеддеру
`--hf-overrides '{"architectures":["GteNewModel"]}'`.

Установите два окружения из корня репозитория.

```bash
uv sync --locked --extra judge
uv sync --project engines/ragu --locked --no-dev
```

Каждый скрипт запускает свой HTTP-сервер RAGU на свободном локальном порту,
прогоняет нужные этапы и останавливает сервер. OpenAI-совместимые сервисы
моделей должны быть доступны к запуску.

```bash
bash examples/ragu/local.sh
bash examples/ragu/query_plan.sh
bash examples/ragu/gigachat_query_plan.sh
```

Параметры находятся в [run.sh](../../examples/ragu/run.sh). Qwen использует
`https://api.vsellm.ru/v1` для LLM и `http://127.0.0.1:8080/v1` для
эмбеддера. Профиль GigaChat использует локальные vLLM на портах 8000 и 8002
с ключом `local-vllm-placeholder`, как в Slurm. Судья
`gemini-3-flash-preview` использует vsellm. Скрипт запрашивает ключ vsellm
без отображения при вводе.

Скрипты выполняют индексацию простым чанкером (2048 символов, overlap 0,
LLM-суммаризация включена), инференс с `qa_top_k=20` и оценку. Батч
эмбеддера — 32. Если индекс уже готов, клиент сверяет его параметры и
отпечаток корпуса. Можно выбрать этап `index`, `infer` или `evaluate`.
Например, `bash examples/ragu/query_plan.sh infer` использует готовый индекс.
Чтобы сменить датасет или ограничить смоук, измените `DATASET_PATH`,
`LIMIT_DOCS` и `LIMIT_QUESTIONS` в `run.sh`.

Индекс хранится в `generated/ragu-experiments/<датасет>/<профиль>/index`.
Ответы и оценка лежат в соседних каталогах по режимам. Оценка использует
текущий CLI с BL-рубриками. Сервер использует ревизию RAGU из `engines/ragu/uv.lock`.

## Формат ответа

`always_answer: true` убирает разрешение на отказ. При `reason_first: true`
в `<i>.txt` сохраняется финальный Answer, а полный текст с Thought попадает в
`raw_answer` в `<i>.context.json`.

## Оценка ответов

Для BL и других датасетов используйте общую команду
[`python -m natural_rag_evals evaluate`](../../README.md#оценка-llm-судьёй).
