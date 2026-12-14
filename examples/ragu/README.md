# Прогоны RAGU на BL

[run.sh](run.sh) запускает конфигурацию `gigachat_query_plan` на `bl_tiny`.
Скрипт поднимает HTTP-сервер RAGU на свободном локальном порту и останавливает
его после индексации или инференса. К началу прогона должны работать два
OpenAI-совместимых сервиса vLLM для GigaChat и эмбеддера.

Из корня репозитория установите окружения и запустите нужные этапы по очереди.

```bash
uv sync --locked --extra judge
uv sync --project engines/ragu --locked --no-dev
bash examples/ragu/run.sh index
bash examples/ragu/run.sh infer
bash examples/ragu/run.sh evaluate
```

Этап `index` строит индекс, `infer` использует готовый индекс для генерации
ответов, а `evaluate` оценивает сохранённые ответы.
При использовании готового индекса скрипт сверяет параметры индексации,
а клиент проверяет отпечаток корпуса.
Этап `evaluate` запрашивает ключ OpenRouter для судьи
`google/gemini-3-flash-preview` (`https://openrouter.ai/api/v1`) и оценивает ответы
по BL-рубрикам. Сервер использует ревизию RAGU из `engines/ragu/uv.lock`.

## Конфигурации

| Конфигурация | Поиск | LLM для графа и ответов | Эмбеддер | Источник |
|---|---|---|---|---|
| `gigachat_query_plan` | `query_plan` | `gigachat-3.1-lightning` на `http://127.0.0.1:8000/v1` | `gte-multilingual-base` на `http://127.0.0.1:8002/v1` | Slurm-команда для `bl_tiny` в `cascade/README.md` на ревизии `4f45f65` |
| `local` | `local` | `qwen/qwen3-vl-8b-instruct` через `https://api.vsellm.ru/v1` | `/data` на `http://127.0.0.1:8080/v1` | Смоук на `bl_tiny` из `runs/test_all.py` в ветке `main` |
| `query_plan` | `query_plan` | `qwen/qwen3-vl-8b-instruct` через `https://api.vsellm.ru/v1` | `/data` на `http://127.0.0.1:8080/v1` | Инференс на `bl_tiny` по готовому индексу из `README.md` в ветке `main` |

Режим `local` запускает графовый поиск напрямую. Режим `query_plan`
планирует подзапросы и передаёт их тому же графовому поиску. Обе конфигурации
Qwen использовали `generated/ragu-experiments/<датасет>/qwen/index` и
сохраняли ответы в соседних каталогах `local/answers` и `query_plan/answers`.
`/data` — имя модели в запросе к эмбеддеру. Чекпойнт в исходных командах
не указан.

Для локальных vLLM скрипт передаёт ключ `local-vllm-placeholder`. В Slurm
использовались модели из `/userspace/kms/models/gigachat-3.1-lightning` и
`/userspace/kms/models/gte-multilingual-base`. GigaChat запускался с
`--max-model-len 32768`, эмбеддер с `--hf-overrides '{"architectures":["GteNewModel"]}'`.

Общие настройки трёх конфигураций включали размер чанка 2048 символов,
overlap 0 и LLM-суммаризацию при индексации. Размерность эмбеддингов — 768,
батч — 32. При инференсе использовались `qa_top_k=20`, `use_chunks=true` и
`use_summary=false`.

Датасет задаётся через `DATASET_PATH` в [run.sh](run.sh). Индекс GigaChat
хранится в `generated/ragu-experiments/<датасет>/gigachat/index`. Ответы и
`eval_results.json` лежат в `generated/ragu-experiments/<датасет>/gigachat/query_plan`,
ответы в подкаталоге `answers/`.
