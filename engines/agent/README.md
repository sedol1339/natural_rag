# Агент над исходным корпусом

Движок `engines/agent/serve.py` реализует Chat Completions с function calling.
Конфиги `agent_bash_thinking`, `agent_grep` и `agent_python` запускают `Qwen3.6-35B-A3B`
через vLLM с пресетом `Qwen3.6-35B-A3B-BF16-thinking`, MTP, включённым
thinking mode и поддержкой `tool_choice=auto`.
Задайте каталог локальных чекпойнтов в `MODELS_DIR`.
Каталог весов Qwen можно переопределить через `LLM_MODEL_PATH`, порт — через
`LLM_PORT` (по умолчанию 8000).

## Сборка и запуск

Из корня репозитория в Linux с Docker и активированным окружением проекта:

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-agent engines/agent
# Проверка с локальной заглушкой, без запросов к провайдерам
python engines/agent/smoke.py
```

Пример запуска с локальной Qwen3.6-35B-A3B:

```bash
export MODELS_DIR=/mnt/rag-data/models
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/agent/configs/agent_bash_thinking.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --limit-questions 2
stop_rest_api
```

Для готового индекса пропустите index. Для полной оценки уберите --limit-questions.
В runs/all_experiments.sh блок agent_bash_thinking включается через RUN_AGENT=1.
При ручной работе вызывайте stop_rest_api и после ошибки клиента.

| Конфиг | Инструменты модели |
|---|---|
| agent_grep | grep (регулярные выражения rg), read_file, list_files |
| agent_bash_thinking | bash с rg, grep, sed, awk, jq и стандартными утилитами |
| agent_bash_tools | bash, Qwen без thinking, первый вызов инструмента обязателен |
| agent_dense_bash_tools | как agent_bash_tools, с топ-10 чанков Dense до первого вызова Bash |
| agent_dense_bash_tools_llms | как agent_dense_bash_tools, с введением llms.txt |
| agent_dense_bash_tools_roc | как agent_dense_bash_tools_llms, с тематическими сводками в корпусе и Dense |
| agent_python | bash и отдельный вызов python |
| agent_qwen3_5_9b_bash | bash, модель qwen/qwen3.5-9b через OpenRouter |

Конфиг `agent_bash_tools` использует пресет `Qwen3.6-35B-A3B-BF16-tools`.
Флаг движка `--require-first-tool` задаёт `tool_choice=required` на первом
шаге каждого вопроса, последующие шаги используют `auto`.
Блок эксперимента включается через RUN_AGENT_TOOLS=1.

Конфиг [agent_dense_bash_tools](configs/agent_dense_bash_tools.sh) требует
веса `$MODELS_DIR/gte-multilingual-base`. Индексация сохраняет исходные файлы
и строит Dense-индекс в том же каталоге (512 токенов, перекрытие 64).
Для каждого вопроса `--dense-top-k 10` добавляет в промпт до десяти чанков
с путями к файлам. Они сохраняются в `extra.context`. После перезапуска
движок загружает готовые векторы. Блок включается через RUN_DENSE_AGENT_TOOLS=1.

Для Qwen3.5-9B через OpenRouter подключите `engines/agent/configs/agent_qwen3_5_9b_bash.sh` и задайте
`OPENROUTER_KEY`. GPU и MODELS_DIR не нужны. При необходимости задайте
`OPENROUTER_PROXY` перед `run_rest_api` для HTTPS-запросов движка.
Для модели судьи настройка считывается при подключении `runs/serve_judge.sh`.
Используйте `--answer-timeout 2400` в `infer`.
Блок эксперимента в runs/all_experiments.sh включается через RUN_AGENT_QWEN=1.

Для DeepSeek V4.1 Flash 1017 используйте конфиги
`agent_deepseek_v4_1_flash_1017_bash` и `agent_deepseek_4.1_bash_llms`.
Блоки включаются через RUN_AGENT_DEEPSEEK=1 и RUN_AGENT_DEEPSEEK_LLMS=1
соответственно. Настройки OpenRouter такие же, как для Qwen. В варианте с
введением его по умолчанию пишет Kimi K3.

Для своего варианта создайте конфиг с уникальным CONFIG_NAME по примеру
`agent_bash_thinking.sh`: вызовите `prepare_rest_api`, зарегистрируйте модель через
`serve_models` и передайте в `run_agent_api` имена инструментов через запятую
и имя модели для движка. Баш может вызывать Python
из общего образа. Для строго ограниченного поиска используйте agent_grep.

## Введение в предметную область

Для сравнения с обычным Qwen подключите конфиг `agent_qwen3_5_9b_bash_llms`
(блок RUN_AGENT_QWEN_LLMS=1). При каждой индексации после записи документов
`moonshotai/kimi-k3` через OpenRouter получает задание, agent_description.txt,
путь /corpus/docs и Bash. Модель сама выбирает файлы для чтения. Размер корпуса
не меняет этот процесс. Задайте AGENT_GUIDE_MODEL для смены модели и
AGENT_GUIDE_STEPS для ограничения числа шагов (по умолчанию 32, до 96 команд).
Команды и usage сохраняются в work/llms.debug.json. Если черновик длиннее
9000 знаков с пробелами, модель один раз сокращает его. При повторном превышении
индексация завершается ошибкой. Qwen получает index/llms.txt с каждым вопросом,
в том числе после перезапуска. В обычном конфиге вызовов LLM при индексации нет.

## Reasoning over Corpus (ROC)

Конфиг [agent_dense_bash_tools_roc](configs/agent_dense_bash_tools_roc.sh)
включается в `runs/all_experiments.sh` через `RUN_DENSE_AGENT_TOOLS_ROC=1`.
Для ручного запуска подключите его вместо `agent_bash_thinking.sh` в примере выше.
Понадобятся `OPENROUTER_KEY` и те же локальные модели, что у `agent_dense_bash_tools`.

После подготовки введения та же модель (`AGENT_GUIDE_MODEL`, по умолчанию
`moonshotai/kimi-k3`) выполняет 20 последовательных Bash-сессий.
`AGENT_ROC_ITERATIONS` задаёт число сессий, `AGENT_GUIDE_STEPS` ограничивает число
шагов в каждой. Один шаг может включать несколько команд. Каждая сессия начинает
новый диалог и получает задание сопоставить источники по вопросам, на которые
трудно ответить с помощью лексического или векторного поиска.

Отдельный контейнер без сети получает рабочую копию `docs/` с правом записи.
Модель читает `docs/_llms.txt`, ведёт заметки в `docs/autosummary_todo.txt` и
создаёт или редактирует `docs/autosummary_*.txt`. Эти имена в корне исходного
корпуса зарезервированы. Трассы с командами и usage лежат в `work/roc/01.json`
и далее по номеру сессии.

Перед Dense-индексацией движок удаляет оба служебных файла, переносит только
готовые сводки в `index/docs/` и `catalog.jsonl` и очищает рабочую копию.
Если сводок нет, индексация завершается ошибкой. Сводки получают
`metadata.generated_by=roc`. Векторы строятся по оригиналам и сводкам вместе.
Число документов в ответе API и отпечаток корпуса относятся к исходному датасету.
В манифесте `roc_documents` хранит число сводок. При каждом вопросе агент получает
введение из `index/llms.txt` и подсказку искать сводки и проверять их по источникам.

### Подключение ROC к другому движку

1. Добавьте в Dockerfile копирование `/corpus_agent/` из контекста
   `rest_api_rag`, как в [Dockerfile агента](Dockerfile). Модули используют
   стандартную библиотеку и общий HTTP-пакет.
2. Подключите [runs/corpus_agent.sh](../../runs/corpus_agent.sh) и вызовите
   `start_roc_sandbox` между `prepare_rest_api` и `start_engine`. Для Bash
   используется образ `AGENT_IMAGE`. Конфиг для инференса по готовому индексу
   может обойтись без этого контейнера, если движок не использует Bash в ответах.
3. На сервере откройте `Sandbox("/roc-ipc/agent.sock")` из `corpus_agent.agent`
   и закройте его при остановке. Для готового введения вызовите
   [build_roc](../../natural_rag_evals/rest_api_rag/corpus_agent/roc.py)
   с каталогом исходных текстов и их ID. В `options` нужны `openai_base_url`,
   `model_timeout`, `guide_model`, `guide_steps` и `roc_iterations`.
   Функция возвращает список дополнительных документов в формате API.
   Передайте его вместе с оригиналами своему индексатору.

## Индекс и ответы

POST /v1/index принимает пустой объект params. По флагу accepts_text_path в health
CLI передаёт исходный путь относительно docs/ в metadata.text_path с расширением
и суффиксом ревизии. Для клиентов без пути сохраняется числовое имя.
Движок записывает полученный text как UTF-8 без изменений.
catalog.jsonl хранит file, id, title и metadata. При открытии движок использует
сохранённые документы и загружает `llms.txt`, если он был создан при индексации.

POST /v1/answer поддерживает params.max_steps (минимум 2) и params.debug
(по умолчанию true). В поле `extra` файла `answers/<i>.json` сохраняются вызовы, результаты,
время, модель и usage, если его вернул провайдер. Лимиты AGENT_MAX_STEPS=16
и AGENT_MAX_CALLS=24 задаются перед run_rest_api. Последний шаг отведён
под финальный ответ. Учитывайте размер контекста модели при выборе лимитов.
Для одной команды отведены 10 секунд и 16 КиБ объединённого stdout/stderr.
При превышении лимита команда останавливается. У каждого вызова новая оболочка.
Файлы в /tmp сохраняются между шагами одного вопроса.

## Изоляция

Из образа AGENT_IMAGE (по умолчанию natural-rag-agent) запускаются сервер
и sandbox для чтения. Конфиг ROC также запускает sandbox для записи.
Сервер получает /index с записью, /work и ключ модели. Он создаёт Unix-сокет
в отдельном временном каталоге. Sandbox подключается к сокету, видит каталог
сокета и тот же индекс в /corpus только для чтения. Корпус доступен сразу после
index. Сеть sandbox отключена, ключи и Docker socket туда не передаются.
Для scratch-файлов выделен tmpfs 64 МиБ. Docker запускается с лимитами 512 МиБ,
64 процесса и квотой одного CPU при поддержке CFS. Дополнительно задаётся
привязка к одному ядру. При потере sandbox перезапустите пару через
stop_rest_api и run_rest_api.
