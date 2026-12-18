# Запуск экспериментов

[all_experiments.sh](all_experiments.sh) содержит эксперименты на `bl_medium`.
Каждый этап можно выполнить отдельно в том же сеансе Bash. Для нового
эксперимента добавьте блок начиная с `DATASET_NAME` и подключите нужный
конфиг. Общие функции подключаются один раз.

## Подготовка

Выполняйте команды из корня репозитория в Linux. Для RAGU нужны Docker,
`curl`, `setsid` или пользовательский systemd, vLLM в отдельном окружении и локальные чекпойнты моделей.
Пересоберите образ, если он ещё не поддерживает `--index-params` и `--query-params`.

```bash
uv sync --locked --extra judge
source .venv/bin/activate
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-ragu engines/ragu
```

Для фонового запуска из корня проекта с активным окружением достаточно команды

```bash
source runs/common.sh && start_llm_proxy
```

Если прокси уже отвечает, команда оставляет его работающим. Без установленного
шаблона она запускает Python через `setsid`. Лог по умолчанию находится в
`generated/llm-proxy-8100.log`. Для запуска на переднем плане выполните
`python -m natural_rag_evals.llm_http_proxy`.

Для автозапуска и перезапуска при сбоях можно установить службу.
Шаблон рассчитан на репозиторий в
`~/workdir/natural_rag` и vLLM в `~/.local/bin/vllm`. Чтобы изменить
`VLLM_BIN` и `VLLM_STARTUP_TIMEOUT`, задайте их в
`~/.config/natural-rag/models.env` и перезапустите службу после остановки моделей.

```bash
mkdir -p ~/.config/systemd/user
install -m 644 natural_rag_evals/llm_http_proxy/natural-rag-models@.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now natural-rag-models@8100.service
```

Для работы после выхода из последней SSH-сессии нужен включённый linger пользователя systemd.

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
start_llm_proxy
DATASET_NAME=bl_tiny
source engines/ragu/configs/ragu_local.sh
source runs/set_paths.sh
run_rest_api
# python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0  # без таймаута
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 300
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_models
```

`source runs/common.sh` задаёт адрес `127.0.0.1:${LLM_PROXY_PORT:-8100}`.
При подготовке движка и вызове `serve_model` Bash повторяет проверку запуска.
Демон обслуживает один эксперимент за раз. Он запускает vLLM, ждёт готовности,
маршрутизирует обращения к моделям и сохраняет логи. Для управления моделями и
смены каталога запросов клиент читает ключ из
`$XDG_RUNTIME_DIR/natural-rag-models-8100.key` (без XDG_RUNTIME_DIR — из
`~/.cache`). Доступ к `/v1/*` открыт всем локальным процессам, включая
вызовы зарегистрированных платных моделей. Используйте доверенный хост.

`stop_rest_api` останавливает контейнеры и вызывает `stop_models`.
Чтобы оставить модели загруженными для следующего эксперимента, выполните
`KEEP_MODELS=1 stop_rest_api`. При совпадении имени, пути, порта, GPU и аргументов
`serve_model` повторно использует процесс. Для смены параметров сначала
выполните `stop_models`. Эта команда снимает все маршруты и останавливает vLLM.
Сам демон продолжает работать. [serve_judge.sh](serve_judge.sh) вызывает
`serve_model openrouter` и задаёт `JUDGE_ARGS` для `evaluate`.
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
После прерывания оценки выполните `stop_models`. Из нового терминала можно
выполнить `source runs/common.sh` и `stop_models` для очистки всего экземпляра.
Проверить состояние и остановить службу можно командами

```bash
curl -s http://127.0.0.1:8100/v1/models
journalctl --user -u natural-rag-models@8100.service -f
systemctl --user stop natural-rag-models@8100.service
```

Для оценки готовых ответов выполните первые пять и последние три команды.

Судья `openai/gpt-6-luna` через OpenRouter проверяет ответы
последовательно. При пропущенных или пустых ответах оценка останавливается
до запроса к судье. `infer` с `--limit-questions` завершает ограниченный
прогон, а `evaluate` требует ответы на все вопросы с рубриками.
Модель задаётся в `serve_judge.sh` при каждом подключении скрипта.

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
Демон дописывает вывод моделей в `generated/vllm-<порт>.log`.
Задайте `ENGINE_LOG_DIR`, чтобы сохранить `server.log` после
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
| `VLLM_BIN`, `VLLM_STARTUP_TIMEOUT` | `~/.local/bin/vllm` в службе, 2700 секунд на модель |
| `MODELS_DIR` | Обязательный путь к каталогу локальных моделей |
| `LLM_MODEL_PATH`, `EMBEDDING_MODEL_PATH` | Подкаталоги `MODELS_DIR` с именами моделей |
| `LLM_PORT`, `EMBEDDING_PORT` | 8000, 8002 |
| `LLM_GPUS`, `EMBEDDING_GPUS` | `CUDA_VISIBLE_DEVICES` или GPU 0 |
| `LLM_GPU_MEMORY_UTILIZATION`, `EMBEDDING_GPU_MEMORY_UTILIZATION` | 0.92, 0.05 |
| `LLM_TENSOR_PARALLEL` | 1 |
| `INFER_TIMEOUT` | 300 секунд на ответ в `all_experiments.sh` |
