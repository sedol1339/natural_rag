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

Для бэкенда OpenRouter прокси использует `OPENROUTER_KEY`. Экспортируйте
его перед запуском соответствующего этапа. Если для доступа к OpenRouter
нужен VPN-прокси, задайте также `OPENROUTER_PROXY`.
Для полного запуска выполните
`bash runs/all_experiments.sh`. Повторный `index` пересобирает индекс с нуля.

## Отдельные этапы

Пример с маленьким датасетом и готовым индексом. Для первого прогона
раскомментируйте строку `index`. Список имён датасетов выводит
`python -m natural_rag.benchmarks`. Для произвольного каталога у CLI остаётся
`--dataset-path` вместо `--dataset`.

```bash
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/ragu/configs/ragu_local.sh
source runs/set_paths.sh
run_rest_api
# python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0  # без таймаута
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 300
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_judge
```

`source runs/common.sh` запускает один прокси на
`127.0.0.1:${LLM_PROXY_PORT:-8100}` для всего сеанса. `stop_rest_api`
останавливает движок и через `stop_models` снимает маршруты моделей и
останавливает vLLM. [serve_judge.sh](serve_judge.sh) регистрирует модель
судьи в том же прокси и задаёт `JUDGE_ARGS` для `evaluate`. SDK получает
ключ-заглушку `local`. После оценки `stop_judge` освобождает маршруты,
если движок уже остановлен.
Прокси слушает только localhost и принимает запросы на `/v1/*` и `/admin/*`
без проверки входящего ключа.
Когда `evaluate` обращается к запущенному локальному прокси, команда после
проверки ответов очищает `requests/evaluate/` и включает запись по шаблону
`evaluate/{header:X-Natural-RAG-Question-Index}/raw`.
Прокси принимает обычный путь или шаблон, в том числе через
`POST /admin/logging` в поле `directory`. Компонент `{header:Имя-Заголовка}`
подставляет значение HTTP-заголовка для каждого запроса. Допустимы латинские буквы,
цифры, дефис и подчёркивание. При отсутствующем или недопустимом значении
компонент пропускается.
Для запросов Chat Completions со строгой JSON Schema прокси по умолчанию
добавляет `provider.require_parameters: true` при отправке в OpenRouter.
Явное значение в запросе имеет приоритет.
`evaluate` дожидается записи логов перед сохранением вердиктов.
Прокси дописывает служебный вывод в `generated/llm-proxy.log`.
Путь можно задать через `LLM_PROXY_LOG_FILE` перед подключением `common.sh`.
`stop_llm_proxy` завершает процесс вручную.
Если Bash завершился досрочно, прокси сам перестаёт принимать запросы и
дописывает логи.
После прерывания `evaluate` в открытой интерактивной оболочке вызовите
`stop_judge` вручную.
Для оценки готовых ответов выполните первые четыре и последние три команды.

По умолчанию судья `google/gemini-3-flash-preview` через OpenRouter проверяет ответы
последовательно. При пропущенных или пустых ответах оценка останавливается
до запроса к судье. `infer` с `--limit-questions` завершает ограниченный
прогон, а `evaluate` требует ответы на все вопросы с рубриками.
Для смены модели задайте `JUDGE_MODEL_NAME` перед подключением `serve_judge.sh`.

## Пути и конфигурация

[set_paths.sh](set_paths.sh) вычисляет пути относительно
`generated/$DATASET_NAME/$CONFIG_NAME`. Для каждого варианта настроек
задавайте уникальный `CONFIG_NAME`, чтобы сохранить результаты разных запусков.

| Переменная | Путь | Флаг завершения |
|---|---|---|
| `INDEX_DIR` | `index/` | `index/.done` |
| `WORK_DIR` | `work/` | Рабочие файлы движка и кэш RAGU |
| `ANSWERS_DIR` | `answers/` | `answers/.done` |
| `EVAL_DIR` | `evals/` | `evals/.done` |

Проверяйте флаги через `test -f`. Каждый этап удаляет собственный старый
флаг и создаёт его после успешной записи. `index` очищает каталог индекса
перед сборкой. `infer` сохраняет каталог ответов и обновляет файлы ответов
на выбранные вопросы. После сбоя запустите этап заново. После пересборки
индекса выполните `infer` для всех вопросов и заново запустите `evaluate`,
чтобы получить результаты для нового индекса.

Для другого рабочего каталога задайте `WORK_DIR` перед подключением
`common.sh`. Индекс и рабочий каталог должны находиться вне друг друга.
Оба сохраняются после `stop_rest_api`.
Задайте `ENGINE_LOG_DIR`, чтобы сохранить `server.log` и `vllm-*.log` после
остановки. Каждый запуск создаёт внутри этого каталога отдельный подкаталог
`engine.XXXXXX`.

Дашборд находит завершённые оценки по `generated/<dataset_name>/<config>/evals/.done`
и загружает оценённые ответы и `rubric_evals` из `evals/<номер>.json` с помощью
класса, заданного датасетом. Для старых вердиктов дашборд берёт ответ из
соседнего каталога `answers/`. Рубрики берутся из датасета. Команда `evaluate`
пропускает вопросы без рубрик. После обновления ответов запустите `evaluate` заново.

[common.sh](common.sh) задаёт порт движка 8080. Клиент по умолчанию
использует `http://127.0.0.1:8080`, для другого сервера передайте `--url`.
Функция `run_rest_api` из конфига готовит каталоги, запускает нужные
модели и контейнер, затем ждёт готовности API. Конфиг для удалённого API
может пропустить вызовы vLLM и передать `OPENAI_API_KEY` из окружения
в `start_engine`. Общая функция `stop_rest_api` удаляет основной и вспомогательные контейнеры,
снимает маршруты прокси и останавливает процессы vLLM.
При ошибке в `all_experiments.sh`
срабатывает обработчик выхода. При ручном запуске вызывайте
`stop_rest_api` и после ошибки клиента.

## Локальные модели RAGU

[Конфиг Qwen3.6-35B-A3B](../engines/ragu/configs/ragu_local.sh) использует
`Qwen3.6-35B-A3B` и `gte-multilingual-base`. Параметры запуска можно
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
| `LLM_GPU_MEMORY_UTILIZATION`, `EMBEDDING_GPU_MEMORY_UTILIZATION` | 0.92, 0.05 |
| `LLM_TENSOR_PARALLEL` | 1 |
| `INFER_TIMEOUT` | 300 секунд на ответ в `all_experiments.sh` |
