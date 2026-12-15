# RAGU

GraphRAG-движок с HTTP-сервером. Датасеты прогоняются через `python -m natural_rag_evals`.

Все команды запускаются из корня репозитория.

## HTTP-сервер

Точка входа сервера — [`engines/ragu/serve.py`](serve.py).
Аргументы `--index-params` и `--query-params` принимают JSON-объекты с
настройками индексации и поиска по умолчанию. Сервер проверяет их при
старте. Параметры запроса (`--params` клиента) имеют приоритет по каждому
ключу верхнего уровня. Готовый индекс открывается с параметрами из манифеста.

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

Сервер использует `graph-ragu` **0.1.0** из
форка [`XieN-N/RAGU`](https://github.com/XieN-N/RAGU); точная ревизия указана в
[`pyproject.toml`](pyproject.toml). Она отличается от тега `v0.1.0` основного
репозитория `RaguTeam/RAGU`, в частности содержит decision model.
`LLM_CACHE` и `LLM_DEBUG_CACHE`, если заданы, должны указывать за пределы каталога
индекса.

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

`POST /v1/index` принимает опциональную строку `agent_description` на верхнем
уровне JSON. CLI `index` читает её из `agent_description.txt` в корне датасета.
RAGU сохраняет описание в манифесте и использует его для подготовки поисковых
запросов и генерации ответов. В режимах без планировщика подготовка запроса
требует одного дополнительного вызова LLM. Если запрос изменился, RAGU пишет его
в поле `search_query` файла контекста для replay. Чтобы применить описание к
готовому индексу, соберите индекс в новом пустом каталоге.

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

[Сценарий экспериментов](../../runs/all_experiments.sh) подключает
[`ragu_gigachat_local`](configs/ragu_gigachat_local.sh). GigaChat 3.1 Lightning строит граф
и отвечает на вопросы. Режим `local` выполняет графовый поиск напрямую.
Эмбеддер — `gte-multilingual-base`. Обе модели запускаются через vLLM.
Установка и команды отдельных этапов описаны в [runs/README.md](../../runs/README.md).

### Другие конфигурации из прошлых прогонов

У этих вариантов пока нет отдельных скриптов в `configs/`. Режим
`query_plan` планирует подзапросы и передаёт их графовому поиску.

| Конфигурация | Поиск | LLM для графа и ответов | Эмбеддер | Источник |
|---|---|---|---|---|
| `gigachat_query_plan` | `query_plan` | `gigachat-3.1-lightning` на `http://127.0.0.1:8000/v1` | `gte-multilingual-base` на `http://127.0.0.1:8002/v1` | Slurm-команда для `bl_tiny` в `cascade/README.md` на ревизии `4f45f65` |
| `local` | `local` | `qwen/qwen3-vl-8b-instruct` через `https://api.vsellm.ru/v1` | `/data` на `http://127.0.0.1:8080/v1` | Смоук на `bl_tiny` из `runs/test_all.py` в ветке `main` |
| `query_plan` | `query_plan` | `qwen/qwen3-vl-8b-instruct` через `https://api.vsellm.ru/v1` | `/data` на `http://127.0.0.1:8080/v1` | Инференс по готовому индексу из `README.md` в ветке `main` |

Оба варианта Qwen использовали индекс
`generated/ragu-experiments/<датасет>/qwen/index` и соседние каталоги
`local/answers` и `query_plan/answers`. Имя модели эмбеддера в запросах —
`/data`, чекпойнт в исходных командах не указан. Для нового сценария
эмбеддеру нужен другой порт, поскольку 8080 занят сервером движка.

Во всех трёх вариантах размер чанка составлял 2048 символов, перекрытие — 0,
LLM-суммаризация была включена. Размерность эмбеддингов — 768, батч — 32.
При поиске использовались `qa_top_k=20`, `use_chunks=true` и `use_summary=false`.

## Формат ответа

`always_answer: true` убирает разрешение на отказ. При `reason_first: true`
в `<i>.txt` сохраняется финальный Answer, а полный текст с Thought попадает в
`raw_answer` в `<i>.context.json`.

## Оценка ответов

Для BL и других датасетов используйте общую команду
[`python -m natural_rag_evals evaluate`](../../README.md#оценка-llm-судьёй).
