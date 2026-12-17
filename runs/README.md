# Запуск экспериментов

[all_experiments.sh](all_experiments.sh) содержит эксперименты на `bl_medium`.
Каждый этап можно выполнить отдельно в том же сеансе Bash. Для нового
эксперимента добавьте блок начиная с `DATASET_NAME` и подключите нужный
конфиг. Общие функции подключаются один раз.

## Подготовка

Выполняйте команды из корня репозитория в Linux. Для RAGU нужны Docker,
`curl`, `setsid`, vLLM в отдельном окружении и локальные чекпойнты моделей.
Пересоберите образ, если он ещё не поддерживает `--index-params` и `--query-params`.

```bash
uv sync --locked --extra judge
source .venv/bin/activate
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-ragu engines/ragu
```

Для конфигов RAGU и Dense с локальными моделями задайте `MODELS_DIR`.
На GPU-сервере используйте `export MODELS_DIR=/mnt/rag-data/models`.

Задайте `OPENROUTER_KEY` в окружении для платной оценки. Ключ проверяется
только на этапе `evaluate`. Для полного запуска выполните
`bash runs/all_experiments.sh`. Повторный `index` пересобирает индекс с нуля.

## Отдельные этапы

Пример с маленьким датасетом и готовым индексом. Для первого прогона
раскомментируйте строку `index`. Список имён датасетов выводит
`python -m natural_rag.benchmarks`. Для произвольного каталога у CLI остаётся
`--dataset-path` вместо `--dataset`.

```bash
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/ragu/configs/ragu_gigachat_local.sh
source runs/set_paths.sh
run_rest_api
# python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0  # без таймаута
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 300
stop_rest_api
```

Для ручного прогона с записью запросов задайте `RAG_LOG_REQUESTS=1` перед
`run_rest_api` и вызывайте `run_model_phase index` и `run_model_phase infer`
с теми же аргументами.

Для оценки готовых ответов достаточно первых четырёх строк и команды

```bash
OPENAI_API_KEY=${OPENROUTER_KEY:?Укажите ключ судьи в OPENROUTER_KEY} \
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
```

Судья `google/gemini-3-flash-preview` через OpenRouter проверяет ответы
последовательно. При пропущенных или пустых ответах оценка останавливается
до запроса к судье. `infer` с `--limit-questions` завершает ограниченный
прогон, а `evaluate` требует ответы для всего датасета.

## Пути и конфигурация

[set_paths.sh](set_paths.sh) вычисляет пути относительно
`generated/$DATASET_NAME/$CONFIG_NAME`. Для каждого варианта настроек
задавайте уникальный `CONFIG_NAME`, чтобы сохранить результаты разных запусков.

| Переменная | Путь | Флаг завершения |
|---|---|---|
| `INDEX_DIR` | `index/` | `index/.done` |
| `WORK_DIR` | `work/` | Рабочие файлы движка и кэш RAGU |
| `ANSWERS_DIR` | `answers/` | `answers/.done` |
| `EVAL_DIR` | `eval_results.json` | `eval_results.json.done` |

Проверяйте флаги через `test -f`. Каждый этап удаляет собственный старый
флаг и результаты перед вычислениями и создаёт флаг после успешной записи.
После сбоя запустите этап заново. После пересборки индекса заново выполните
`infer` и `evaluate`, чтобы получить результаты для нового индекса.

Для другого рабочего каталога задайте `WORK_DIR` перед подключением
`common.sh`. Индекс и рабочий каталог должны находиться вне друг друга.
Оба сохраняются после `stop_rest_api`.
Задайте `ENGINE_LOG_DIR`, чтобы сохранить `server.log` и `vllm-*.log` после
остановки. Каждый запуск создаёт внутри этого каталога отдельный подкаталог
`engine.XXXXXX`.

Дашборд ищет `eval_results.json` во всех подкаталогах `generated/`.
У прогонов, выполненных до появления флагов, остаются доступными прежние
артефакты и отчёты.

[common.sh](common.sh) задаёт порт движка 8080. Клиент по умолчанию
использует `http://127.0.0.1:8080`, для другого сервера передайте `--url`.
Функция `run_rest_api` из конфига готовит каталоги, запускает нужные
модели и контейнер, затем ждёт готовности API. Конфиг для удалённого API
может пропустить вызовы vLLM и передать `OPENAI_API_KEY` из окружения
в `start_engine`. Общая функция `stop_rest_api` удаляет основной и вспомогательные контейнеры и
останавливает запущенные процессы vLLM. При ошибке в `all_experiments.sh`
срабатывает обработчик выхода. При ручном запуске вызывайте
`stop_rest_api` и после ошибки клиента.

## Логи запросов к моделям

`all_experiments.sh` включает прозрачный перехват для индексации и инференса
по умолчанию. Нужны Linux с поддержкой Local Capture (ядро 6.8 и новее),
`/dev/net/tun`, `openssl`, `mitmdump` (проверен 12.3.2) и возможность
загрузить eBPF через `sudo` без интерактивного ввода пароля.
Установите mitmproxy через `uv tool install mitmproxy`. Скрипт ищет команду
в `~/.local/bin` и `PATH`. Путь можно задать через `MITMDUMP_BIN`.
Для прогона без захвата задайте `RAG_LOG_REQUESTS=0`.

После готовности REST API общий запуск включает Local Capture для PID
движка на хосте. Сетевые адреса моделей остаются прежними. Каждая фаза
записывает запросы и ответы к моделям в `requests_index/raw/` или
`requests_infer/raw/` рядом с `index/`. Новый прогон добавляет файлы
к имеющимся. Запросы LLM-судьи выполняются после остановки захвата.
`stop_rest_api` останавливает прокси и удаляет временный CA. При заданном
`ENGINE_LOG_DIR` диагностика прокси сохраняется в `mitmdump.log`.

Для захвата HTTPS общий запуск создаёт CA на время прогона и подключает его
к контейнеру для чтения через `REQUESTS_CA_BUNDLE` и `SSL_CERT_FILE`.
Общий запуск также использует публичный CA mitmproxy с хоста
Docker, если доступен `~/.mitmproxy/mitmproxy-ca-cert.pem`. Для другого
пути задайте `MITMPROXY_CA_CERT` перед `run_rest_api`. Пустое значение
`MITMPROXY_CA_CERT=` отключает подключение CA из домашнего каталога.

## Локальные модели RAGU

[Конфиг GigaChat](../engines/ragu/configs/ragu_gigachat_local.sh) использует
`gigachat-3.1-lightning` и `gte-multilingual-base`. Параметры запуска можно
задать в окружении перед подключением скриптов.

| Переменная | Значение по умолчанию |
|---|---|
| `RAGU_IMAGE` | `natural-rag-ragu` |
| `RAGU_LOG_LEVEL` | `TRACE` для логов индексации и поиска |
| `VLLM_BIN`, `VLLM_STARTUP_TIMEOUT` | `vllm`, 2700 секунд на модель |
| `MODELS_DIR` | Обязательный путь к каталогу локальных моделей |
| `LLM_MODEL_PATH`, `EMBEDDING_MODEL_PATH` | Подкаталоги `MODELS_DIR` с именами моделей |
| `LLM_PORT`, `EMBEDDING_PORT` | 8000, 8002 |
| `LLM_GPUS`, `EMBEDDING_GPUS` | `CUDA_VISIBLE_DEVICES` или GPU 0 |
| `LLM_GPU_MEMORY_UTILIZATION`, `EMBEDDING_GPU_MEMORY_UTILIZATION` | 0.65, 0.2 |
| `LLM_TENSOR_PARALLEL` | 1 |
| `INFER_TIMEOUT` | 300 секунд на ответ в `all_experiments.sh` |
