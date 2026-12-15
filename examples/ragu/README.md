# Прогоны RAGU на BL

[run.sh](run.sh) запускает конфигурацию `gigachat_query_plan` на выбранном датасете BL.
Для каждого этапа `index` и `infer` скрипт запускает GigaChat и эмбеддер
в отдельных процессах vLLM, ждёт готовности обоих API и поднимает контейнер
RAGU на свободном локальном порту. Контейнер использует сеть хоста Linux для
доступа к vLLM на `127.0.0.1`. При завершении этапа, ошибке, SIGINT или
SIGTERM скрипт удаляет контейнер и останавливает процессы vLLM.

Из корня репозитория установите окружение клиента, соберите образ и запустите
нужные этапы по очереди. На машине с GPU для `index` и `infer` нужны Docker,
`curl`, `setsid`, установленный vLLM (команда в `PATH` или путь в `VLLM_BIN`)
и локальные чекпойнты.

```bash
uv sync --locked --extra judge
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-ragu engines/ragu
bash examples/ragu/run.sh index medium
bash examples/ragu/run.sh infer medium
bash examples/ragu/run.sh evaluate medium
```

Второй аргумент выбирает датасет. `tiny` (по умолчанию) соответствует `bl_tiny`,
`medium` — `bl_medium`, `full` — полному `bl`.

Этап `index` строит индекс, `infer` использует готовый индекс для генерации
ответов, а `evaluate` оценивает сохранённые ответы.
При индексации в терминале отображаются отдельные прогресс-бары RAGU для
разбиения документов, извлечения сущностей и связей и векторизации. Итоговый
JSON по-прежнему выводится в stdout.
Перед инференсом нужен завершённый индекс. RAGU проверяет контрольные суммы
его файлов, скрипт сверяет параметры индексации, а клиент проверяет отпечаток
корпуса. Таймаут одного ответа по умолчанию составляет 300 секунд. Его можно
изменить через `INFER_TIMEOUT`. При таймауте скрипт выводит номер вопроса и
причину ошибки. Повторный запуск с теми же путями продолжит с первого
несохранённого ответа.
Этап `evaluate` работает через клиент на хосте. Он использует
`OPENROUTER_KEY` из окружения и запрашивает ключ,
если переменная пуста или отсутствует. Судья `google/gemini-3-flash-preview`
(`https://openrouter.ai/api/v1`) оценивает ответы по BL-рубрикам.
Прогресс-бар показывает число обработанных ответов, успешных
оценок и ошибок. При перенаправлении stderr каждое обновление пишется отдельной
строкой. При первой ошибке судьи скрипт выводит номер вопроса и причину в
stderr, отменяет оставшиеся запросы и завершается с кодом `1` до записи отчёта.
При отсутствующих или пустых ответах скрипт завершает оценку
до обращения к судье и записи отчёта. Сервер использует ревизию RAGU из
`engines/ragu/uv.lock`.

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

## Настройки запуска

Пути можно передавать через переменные окружения. Относительные пути
считаются от корня репозитория. Пустое значение использует путь по умолчанию.

| Переменная | Путь по умолчанию |
|---|---|
| `DATASET_PATH` | Каталог из второго аргумента, например `datasets/bl_medium` для `medium`. Заданная переменная имеет приоритет над аргументом. |
| `MODELS_DIR` | `/userspace/kms/models` |
| `LLM_MODEL_PATH` | `$MODELS_DIR/gigachat-3.1-lightning` |
| `EMBEDDING_MODEL_PATH` | `$MODELS_DIR/gte-multilingual-base` |
| `OUTPUT_DIR` | `generated/ragu-experiments/<имя каталога датасета>/gigachat` |
| `INDEX_DIR` | `$OUTPUT_DIR/index` |
| `LLM_CACHE_DIR` | `$OUTPUT_DIR/llm_cache` |
| `RUN_DIR` | `$OUTPUT_DIR/query_plan` |
| `ANSWERS_DIR` | `$RUN_DIR/answers` |
| `EVAL_RESULTS` | `$RUN_DIR/eval_results.json` |

Используйте одинаковые пути к датасету и индексу для `index` и `infer`,
и одинаковый путь к ответам для `infer` и `evaluate`.
Контейнер сохраняет индекс и кэш в каталогах `INDEX_DIR` и `LLM_CACHE_DIR`
на хосте. Для выбора локального образа задайте `RAGU_IMAGE`
(по умолчанию `natural-rag-ragu`).

Для запуска нужны свободные порты `LLM_PORT` и `EMBEDDING_PORT`
(8000 и 8002 по умолчанию).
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
