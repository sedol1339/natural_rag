# Агент над исходным корпусом

Движок `engines/shared/serve.py` реализует Chat Completions с function calling.
Конфиги `agent_bash_thinking`, `agent_grep_thinking` и `agent_python_thinking` запускают `Qwen3.6-35B-A3B`
через vLLM с пресетом `Qwen3.6-35B-A3B-BF16-thinking`, MTP, включённым
thinking mode и поддержкой `tool_choice=auto`.
Задайте каталог локальных чекпойнтов в `MODELS_DIR`.
Каталог весов Qwen можно переопределить через `LLM_MODEL_PATH`, порт — через
`LLM_PORT` (по умолчанию 8000).

## Сборка и запуск

Из корня репозитория в Linux с Docker и активированным окружением проекта:

```bash
docker build -t natural-rag-sandbox natural_rag/agent_sandbox
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag \
  --build-context agent_sandbox=./natural_rag/agent_sandbox \
  -t natural-rag-shared engines/shared
# Проверка с локальной заглушкой, без запросов к провайдерам
python engines/shared/smoke.py
```

Пример запуска с локальной Qwen3.6-35B-A3B:

```bash
export MODELS_DIR=/mnt/rag-data/models
runs/all_experiments.sh plain bl_tiny
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/shared/configs/agent_bash_thinking.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --limit-questions 2
stop_rest_api
```

Для полной оценки уберите --limit-questions.
Инференс запускается командой `runs/all_experiments.sh agent_bash_thinking`.
При ручной работе вызывайте stop_rest_api и после ошибки клиента.

| Конфиг | Инструменты модели |
|---|---|
| agent_grep_thinking | grep (регулярные выражения rg), read_file, list_files |
| agent_bash_thinking | bash с rg, grep, sed, awk, jq и стандартными утилитами |
| agent_bash_tools | bash, Qwen без thinking, первый вызов инструмента обязателен |
| agent_dense_bash_tools | как agent_bash_tools, с топ-10 чанков Dense до первого вызова Bash |
| agent_comb_bash_thinking_bm25 | Dense + BM25 с реранкингом, Bash и search, thinking включён, tool_choice=auto |
| agent_qwen4_comb_bash_thinking_bm25 | Та же схема с локальной Qwen4 FP8, thinking high и лимитом 4096 токенов на шаг. Для Qwen4 по умолчанию выделяется 85% VRAM. |
| [agent_comb_rocsub_bash_thinking_bm25](configs/agent_comb_rocsub_bash_thinking_bm25.sh) | как agent_comb_bash_thinking_bm25, с итоговыми документами ROCsub и введением перед результатами поиска |
| [agent_comb_bash_thinking_plus_bm25](configs/agent_comb_bash_thinking_plus_bm25.sh) | как agent_comb_bash_thinking_bm25, с расширенным системным промптом для проверки источников и полноты ответа (`--thorough-search`) |
| agent_comb_bash_tools | как agent_bash_tools, с топ-10 чанков Dense + BM25 после реранкинга |
| agent_comb_bash_tools_bm25 | как agent_comb_bash_tools, плюс инструмент search для повторного поиска по BM25 |
| agent_dense_bash_tools_llms | как agent_dense_bash_tools, с введением llms.txt |
| agent_dense_bash_tools_roc | как agent_dense_bash_tools_llms, с тематическими сводками в roc/ |
| agent_python_thinking | bash и отдельный вызов python |
| agent_qwen3_5_9b_bash | bash, модель qwen/qwen3.5-9b через OpenRouter |

Конфиг `agent_bash_tools` использует пресет `Qwen3.6-35B-A3B-BF16-tools`.
Флаг движка `--require-first-tool` задаёт `tool_choice=required` на первом
шаге каждого вопроса, последующие шаги используют `auto`.

Конфиг [agent_dense_bash_tools](configs/agent_dense_bash_tools.sh) требует
веса `$MODELS_DIR/gte-multilingual-base`. Заранее постройте `plain` и `dense_512` (512 токенов, перекрытие 64).
Для каждого вопроса `--dense-top-k 10` добавляет в промпт до десяти чанков
с путями к файлам. Они сохраняются в `extra.context`. После перезапуска
движок загружает готовые векторы.

[agent_comb_bash_tools](configs/agent_comb_bash_tools.sh) использует индексы
`plain`, `dense_512` и `bm25`. Как в `dense_512_bm25_rerank`, Dense и BM25
отбирают по 30 чанков. После объединения по RRF до 30 кандидатов поступают
в `Qwen3-Reranker-0.6B`. Агент получает 10 лучших чанков с путями к файлам
до первого обязательного вызова Bash. Выдача сохраняется в `extra.context`.

[agent_comb_bash_tools_bm25](configs/agent_comb_bash_tools_bm25.sh) добавляет
флаг `--bm25-search`. На первом и последующих шагах агент может выбрать Bash
или вызвать `search(query="swamp mummy rare drops", top_k=5)`. Поиск идёт
по всему индексу BM25 без эмбеддингов и реранкинга. В `passages` возвращаются
чанки с путями `file` относительно `/corpus` и оценками `bm25_score`.
Параметр `top_k` принимает от 1 до 10, по умолчанию 5. Вызовы входят
в общий лимит инструментов и сохраняются в `extra.steps` при включённом debug.

В обеих конфигурациях comb каждый вызов модели, включая финальный ответ,
ограничен 4096 токенами генерации (`--max-completion-tokens 4096`).

Для Qwen3.5-9B через OpenRouter подключите `engines/shared/configs/agent_qwen3_5_9b_bash.sh` и задайте
`OPENROUTER_KEY`. GPU и MODELS_DIR не нужны. При необходимости задайте
`OPENROUTER_PROXY` перед `run_rest_api` для HTTPS-запросов движка.
Для модели судьи настройка считывается при подключении `runs/serve_judge.sh`.
Используйте `--answer-timeout 2400` в `infer`.

Для DeepSeek V4.1 Flash 1017 используйте конфиги
`agent_deepseek_4.1_bash` и `agent_deepseek_4.1_bash_llms`.
Настройки OpenRouter такие же, как для Qwen. В варианте с
введением его по умолчанию пишет Kimi K3.

Для нового варианта создайте файл в `configs/` по образцу
[agent_dense_bash_tools_roc.sh](configs/agent_dense_bash_tools_roc.sh).
Первый аргумент `run_agent_api` выбирает локальную Qwen3.6 (`thinking`
или `tools`), локальную `Qwen4-35B-A3B` с thinking либо содержит полный ID модели OpenRouter. По умолчанию доступен
Bash. Флаг `--tools` принимает список инструментов через запятую.
`--dense-top-k N` подключает эмбеддер, `--guide-dir /llms` подключает введение,
`--guide-dir /roc --roc` добавляет введение и сводки. Прочие флаги передаются серверу.
Регистрацией моделей и выбором контейнеров занимается [run.sh](run.sh).

## Введение в предметную область

Для сравнения с обычным Qwen подключите конфиг `agent_qwen3_5_9b_bash_llms`. При сборке `llms` после записи документов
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
запускается командой `runs/all_experiments.sh agent_dense_bash_tools_roc`.
Сначала подготовьте `plain`, `dense_512` и `roc`. Для сборки `roc` нужен `OPENROUTER_KEY`.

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

После последней сессии движок удаляет оба служебных файла, переносит только
готовые сводки в `index/docs/` и `catalog.jsonl` и очищает рабочую копию.
Если сводок нет, индексация завершается ошибкой. Сводки получают
`metadata.generated_by=roc`. Векторы строятся по оригиналам. Для чтения сводок агент использует Bash в `/corpus/roc`.
Число документов в ответе API и отпечаток корпуса относятся к исходному датасету.
В манифесте `roc_documents` хранит число сводок. При каждом вопросе агент получает
введение из `index/llms.txt` и подсказку искать сводки и проверять их по источникам.

### Использование агентов в других движках

Общий [agent_sandbox](../../natural_rag/agent_sandbox) выполняет команды
и ведёт диалог с моделью. Задания, подготовка данных и проверка результатов
для [введения](components/guide.py) и [ROC](components/roc.py) находятся в движке.

1. Добавьте в Dockerfile строку `COPY --from=agent_sandbox` из [Dockerfile](Dockerfile)
   вместе с обычным HTTP-сервером. Скрипт `bash runs/runner/build.sh shared`
   собирает из HEAD оба образа. Для другого движка укажите его имя.
2. Между `prepare_rest_api` и `start_engine` задайте в функции запуска
   `local SANDBOXES=read`, `write` или `read,write`. Выбор определяет доступные
   каталоги на протяжении жизни сервера. По умолчанию оба контейнера разрешают
   Bash. Списки инструментов можно изменить через `SANDBOX_TOOLS` для чтения
   и `SANDBOX_WRITE_TOOLS` для записи. Передайте модели соответствующий список
   в `options.tools` (по умолчанию `["bash"]`).
3. Создайте `Agents(options)` при запуске сервера, передав настройки
   `openai_base_url` и `llm_model`. Зарегистрируйте `agents.close` для очистки
   при остановке, как в [serve.py](serve.py). Вызывайте сессии последовательно.

```python
from natural_rag.agent_sandbox import Agents

agents = Agents(options)
try:
    result = agents.run(sandbox="read", system=system_prompt, prompt=question,
                        max_steps=16, max_calls=24)
finally:
    agents.close()
```

Один вызов `run` начинает новый диалог и очищает `/tmp`. Можно переопределить
модель аргументом `model`. Ответ возвращается в `result["answer"]`, трасса по
умолчанию в `result["extra"]`. Для `sandbox="write"` сервер готовит входные
файлы в `agents.workspace` и сам проверяет результаты перед импортом в индекс.
Рабочие файлы сохраняются между сессиями до остановки контейнеров.

## Индекс и ответы

POST /v1/index принимает пустой объект params. По флагу accepts_text_path в health
CLI передаёт исходный путь относительно docs/ в metadata.text_path с расширением
и суффиксом ревизии. Для клиентов без пути сохраняется числовое имя.
Движок записывает полученный text как UTF-8 без изменений.
catalog.jsonl хранит file, id, title и metadata. Агенты открывают готовый индекс `plain`.
Введение и векторы подключаются отдельными каталогами.

POST /v1/answer поддерживает params.max_steps (минимум 2) и params.debug
(по умолчанию true). В поле `extra` файла `answers/<i>.json` сохраняются вызовы, результаты,
время, модель и usage, если его вернул провайдер. Лимиты AGENT_MAX_STEPS=16
и AGENT_MAX_CALLS=24 задаются перед run_rest_api. Последний шаг отведён
под финальный ответ. Учитывайте размер контекста модели при выборе лимитов.
Для одной команды отведены 10 секунд и 16 КиБ объединённого stdout/stderr.
При превышении лимита команда останавливается. У каждого вызова новая оболочка.
Файлы в /tmp сохраняются между шагами одного вопроса.

## Изоляция

Сервер использует `SHARED_IMAGE` (по умолчанию `natural-rag-shared`).
Он видит `/work` с записью и общие индексы только для чтения.
[Скрипт запуска](../../runs/sandbox.sh) создаёт отдельные контейнеры из
`SANDBOX_IMAGE` (по умолчанию `natural-rag-sandbox`). В каждом есть Unix-сокет
для связи с сервером и каталог `/corpus`. Для `read` это индекс только для
чтения, для `write` — временный каталог, который сервер видит как `/workspace`.
Генерация введения и ответы используют `read`, ROC использует `write`.
Сеть sandbox отключена, ключи и Docker socket туда не передаются.
Для scratch-файлов выделен tmpfs 64 МиБ. Docker запускается с лимитами 512 МиБ,
64 процесса и квотой одного CPU при поддержке CFS. Дополнительно задаётся
привязка к одному ядру. При потере sandbox перезапустите контейнеры через
stop_rest_api и run_rest_api.

## ROCsub

[rocsub](configs/rocsub.sh) строит самостоятельный индекс из документов датасета.
Готовые индексы не нужны. Для Kimi K3 нужен `OPENROUTER_KEY`, для сабагентов
локальный пресет vLLM `Qwen3.6-35B-A3B-BF16-tools`. Для проверки одной сессии
с реальными моделями используется команда

```bash
AGENT_ROC_ITERATIONS=1 runs/all_experiments.sh rocsub bl_tiny
```

По умолчанию Kimi проводит 8 сессий по 64 шага (`AGENT_ROC_ITERATIONS`
и `AGENT_GUIDE_STEPS`). Перед первой сессией введение не генерируется.
В начале каждой сессии промпт просит прочитать или создать `/workspace/README.md`.
После каждой сессии движок проверяет наличие `README.md`, а после последней
также `llms.txt`. Для каждого отсутствующего файла движок один раз запрашивает
его содержимое у Kimi с историей завершённой сессии вне бюджета шагов.
Ответ сохраняется без проверки и повторных запросов.
Промпт просит Kimi создавать файлы `autosummary_*` прямо в `final/` без подпапок
и ссылаться на них по путям вида `docs/autosummary_topic.md`.
Для `llms.txt` ориентир составляет 5500 символов, максимум 9000 с пробелами.
Движок не проверяет длину и не сокращает текст.
В рабочей папке Kimi сохраняет план, гипотезы о вопросах, материалы для сабагентов
и результаты. Обе модели используют Bash из `/corpus`. Корпус доступен обеим
только для чтения. В `/workspace` может писать только Kimi.

- `search(query, top_k=5)` ищет по исходным документам и всем обычным UTF-8
  файлам рабочей папки. Общий BM25-индекс SQLite FTS5 живёт в памяти во время
  сборки. Чанки по 512 токенов с перекрытием 64. Перед каждым поиском движок
  проверяет изменения в рабочей папке, удаляет устаревшие чанки и индексирует
  новые и изменённые файлы. Символические ссылки пропускаются.
- `run_subagents(tasks)` доступен только Kimi. На каждое из 1–10 заданий
  запускается отдельная сессия Qwen с чистой историей. Задания выполняются
  последовательно на одной модели. Ориентир на сессию — 20 непустых ответов
  Qwen. При досрочном завершении Kimi получает одно напоминание. Если ответов
  меньше 20, сборка продолжается. Трассы лежат в `work/rocsub/NN/`.

В индекс попадают введение `index/llms.txt` для каждого вопроса на инференсе
и содержимое `/workspace/final/` в `index/docs/` с каталогом `index/catalog.jsonl`.
Итоговые файлы должны быть непустыми текстами UTF-8. Лимита размера файла нет.
Остальная рабочая папка временная и удаляется при остановке контейнеров.

### Статистика сессий

По завершении каждой сессии `roc` и `rocsub` в лог движка выводится одна
строка с длительностью, входными и выходными токенами Kimi, числом вызовов
Bash и изменениями файлов. Счётчики `created`, `modified`, `deleted` сравнивают
состояние рабочей папки в начале и конце сессии по путям и метаданным.
Для `rocsub` отдельно показаны изменения в `final/`, число задач Qwen, доля
непустых ответов, время ожидания сабагентов, их токены и число запросов BM25.
В токены Kimi входят дополнительные запросы на создание README.md и llms.txt.
При отсутствии usage или трассы задачи сумма неполная и помечена `missing`.

- `opened_docs` показывает долю оригиналов, для которых Linux inotify
  зафиксировал открытие. Открытие файла не означает, что модель прочитала
  его целиком. При переполнении очереди выводится `partial`, при недоступности
  наблюдения — `unavailable`.
- `bm25_docs` показывает число уникальных оригиналов в выдаче BM25 до
  обрезки ответов инструментов. Оба счётчика объединяют Kimi и Qwen
  и сбрасываются в начале каждой сессии.

### Гибридный поиск по корпусу с ROCsub

Для `agent_comb_rocsub_bash_thinking_bm25` нужен готовый `rocsub` того же
датасета. При сборке движок берёт оригиналы из датасета и копирует все
итоговые документы из каталога ROCsub прямо в `docs/`. Например, файл
`final/topic/limits.md` становится `docs/autosummary_limits.md`. При совпадении
имён добавляется номер после префикса. Исходный путь итогового файла хранится
в `metadata.rocsub_path` в `catalog.jsonl`. Пути оригиналов сохраняются.

Векторный индекс и BM25 используют одни и те же чанки объединённого корпуса.
Введение `llms.txt` хранится отдельно и передаётся с каждым вопросом перед
результатами реранкинга. Bash и инструмент `search` работают по тому же корпусу.
После сборки для инференса нужен только собственный индекс конфига.

```bash
runs/all_experiments.sh agent_comb_rocsub_bash_thinking_bm25 bl_tiny
```
