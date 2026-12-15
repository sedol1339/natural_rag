# Прогоны RAGU на BL

[run.sh](run.sh) запускает конфигурацию `gigachat_query_plan` на выбранном датасете BL.
Для каждого этапа `index` и `infer` скрипт запускает GigaChat и эмбеддер
в отдельных процессах vLLM, ждёт готовности обоих API и поднимает HTTP-сервер
RAGU на свободном локальном порту. При завершении этапа, ошибке, SIGINT или
SIGTERM он останавливает запущенные серверы.

Из корня репозитория установите окружения и запустите нужные этапы по очереди.
На машине с GPU для `index` и `infer` нужны `curl`, `setsid`, установленный
vLLM (команда в `PATH` или путь в `VLLM_BIN`) и локальные чекпойнты.

```bash
uv sync --locked --extra judge
uv sync --project engines/ragu --locked --no-dev
bash examples/ragu/run.sh index medium
bash examples/ragu/run.sh infer medium
bash examples/ragu/run.sh evaluate medium
```

Второй аргумент выбирает датасет. `tiny` (по умолчанию) соответствует `bl_tiny`,
`medium` — `bl_medium`, `full` — полному `bl`.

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

По умолчанию скрипт берёт модели из `/userspace/kms/models/gigachat-3.1-lightning`
и `/userspace/kms/models/gte-multilingual-base`. Задайте `LLM_MODEL_PATH` и
`EMBEDDING_MODEL_PATH`, если чекпойнты лежат в других каталогах. Для запуска
нужны свободные порты `LLM_PORT` и `EMBEDDING_PORT` (8000 и 8002 по умолчанию).
Время ожидания каждого vLLM задаёт `VLLM_STARTUP_TIMEOUT` в секундах.

По умолчанию оба процесса используют GPU из `CUDA_VISIBLE_DEVICES` (GPU 0,
если переменная не задана). Выбор устройств можно переопределить через
`LLM_GPUS` и `EMBEDDING_GPUS`. Доли GPU-памяти задают
`LLM_GPU_MEMORY_UTILIZATION` (0.65) и `EMBEDDING_GPU_MEMORY_UTILIZATION` (0.2).
GigaChat запускается с `--max-model-len 32768` и `LLM_TENSOR_PARALLEL=1`,
эмбеддер с `--hf-overrides '{"architectures":["GteNewModel"]}'`.

Общие настройки трёх конфигураций включали размер чанка 2048 символов,
overlap 0 и LLM-суммаризацию при индексации. Размерность эмбеддингов — 768,
батч — 32. При инференсе использовались `qa_top_k=20`, `use_chunks=true` и
`use_summary=false`.

Индекс GigaChat хранится в `generated/ragu-experiments/<датасет>/gigachat/index`. Ответы и
`eval_results.json` лежат в `generated/ragu-experiments/<датасет>/gigachat/query_plan`,
ответы в подкаталоге `answers/`.
