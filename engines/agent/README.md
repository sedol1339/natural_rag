# Агент над исходным корпусом

Движок `engines/agent/serve.py` реализует Chat Completions с function calling.
Нужен доступный из основной машины OpenAI-совместимый сервер с поддержкой
`tool_choice=auto`. Конфиги не запускают vLLM. По умолчанию используются
`https://api.openai.com/v1` и `gpt-4o-mini`. Для авторизации экспортируйте
`OPENAI_API_KEY`. При внешнем API вопрос, описание корпуса и вывод команд
передаются провайдеру.

## Сборка и запуск

Из корня репозитория в Linux с Docker и активированным окружением проекта:

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-agent engines/agent
# Проверка с локальной заглушкой, без запросов к провайдерам
python engines/agent/smoke.py
```

Пример для уже запущенной локальной модели. Задайте её имя в LLM_MODEL.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MODEL="${LLM_MODEL:?Укажите имя модели на сервере}"
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/agent/configs/agent_bash.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --limit-questions 2
stop_rest_api
```

Для готового индекса пропустите index. Для полной оценки уберите --limit-questions.
В runs/all_experiments.sh блок agent_bash включается через RUN_AGENT=1.
При ручной работе вызывайте stop_rest_api и после ошибки клиента.

| Конфиг | Инструменты модели |
|---|---|
| agent_grep | grep (регулярные выражения rg), read_file, list_files |
| agent_bash | bash с rg, grep, sed, awk, jq и стандартными утилитами |
| agent_python | bash и отдельный вызов python |

Для своего варианта создайте конфиг с уникальным CONFIG_NAME и передайте
в run_agent_api имена инструментов через запятую. Баш может вызывать Python
из общего образа. Для строго ограниченного поиска используйте agent_grep.

## Индекс и ответы

POST /v1/index принимает пустой объект params. Каждый text записывается в
docs/000001.txt и далее как UTF-8, включая пробелы и исходные переводы строк.
catalog.jsonl хранит file, id, title и metadata. При открытии движок восстанавливает
документы и проверяет fingerprint. Индексация не вызывает LLM.

POST /v1/answer поддерживает params.max_steps (минимум 2) и params.debug
(по умолчанию true). В answers/*.debug.json сохраняются вызовы, результаты,
время, модель и usage, если его вернул провайдер. Лимиты AGENT_MAX_STEPS=16
и AGENT_MAX_CALLS=24 задаются перед run_rest_api. Последний шаг отведён
под финальный ответ. Учитывайте размер контекста модели при выборе лимитов.
Для одной команды отведены 10 секунд и 16 КиБ объединённого stdout/stderr.
При превышении лимита команда останавливается. У каждого вызова новая оболочка.
Файлы в /tmp сохраняются между шагами одного вопроса.

## Изоляция

Из образа AGENT_IMAGE (по умолчанию natural-rag-agent) запускаются два контейнера.
Сервер получает /index с записью, /work и ключ модели. Он создаёт Unix-сокет
в отдельном временном каталоге. Sandbox подключается к сокету, видит каталог
сокета и тот же индекс в /corpus только для чтения. Корпус доступен сразу после
index. Сеть sandbox отключена, ключи и Docker socket туда не передаются.
Для scratch-файлов выделен tmpfs 64 МиБ. Docker запускается с лимитами 512 МиБ,
64 процесса и квотой одного CPU при поддержке CFS. Дополнительно задаётся
привязка к одному ядру. При потере sandbox перезапустите пару через
stop_rest_api и run_rest_api.
