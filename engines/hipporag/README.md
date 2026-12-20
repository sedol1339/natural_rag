# HippoRAG

## HTTP-сервер

Сервер использует Python 3.12 и CPU-версию PyTorch на Linux x86-64.
Генерация и эмбеддинги выполняются через OpenAI-совместимые API.
В `$HOME/.config/natural-rag/hipporag.env` задайте `OPENAI_API_KEY` и при
необходимости `OPENAI_BASE_URL`, `EMBED_BASE_URL`, `LLM_MODEL`, `EMBED_MODEL`.
Оба API используют один ключ. Имя модели эмбеддингов должно содержать
`text-embedding`, как требует HippoRAG. Модели по умолчанию — `gpt-4o-mini`
и `text-embedding-3-small`. Глубина поиска и число документов для ответа
задаются параметрами запуска `--retrieval-top-k` и `--qa-top-k`.
В конфиге `hipporag` включён `--vllm-embedding-truncation`: vLLM обрезает
длинные входы эмбеддера справа до лимита контекста модели. Полные документы
используются при извлечении фактов. `--qa-prompt-tokens 24000` ограничивает
QA-промпт по приблизительному подсчёту токенов `o200k_base`, включая вопрос
и шаблон. Документы включаются в порядке релевантности, последний может
быть обрезан. При переполнении контекста бюджет уменьшается вдвое.
Индекс и документы в `extra.fragments` сохраняются полностью.
Внутренний SQLite-кэш LLM отключён, чтобы каждый запрос проходил через
общий прокси моделей и записывался в логи, включая попадания в его кэш.

Из корня репозитория:

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-hipporag engines/hipporag
run=generated/hippo-http-01
index="$PWD/$run/bl_tiny/index"
mkdir -p "$index"
docker run --rm --name natural-rag-hipporag \
  --env-file "$HOME/.config/natural-rag/hipporag.env" \
  -p 127.0.0.1:8082:8080 -v "$index:/index" natural-rag-hipporag
```

В окружении общего клиента из другого терминала:

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path datasets/bl_tiny)
answers=generated/hippo-http-01/bl_tiny/answers
api=(--url http://127.0.0.1:8082)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers"
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/hippo-http-01/bl_tiny/evals
```

Для `POST /v1/index` передавайте `params: {}` и при необходимости
`agent_description`. Движок сохраняет описание в манифесте и добавляет
его в системные промпты при фильтрации фактов и генерации ответа.
`POST /v1/answer` принимает
необязательный `params.debug`: при `true` ответ включает найденные документы,
их скоры и длительность генерации, которые клиент сохраняет в поле `extra` файла `answers/<i>.json`.
Сервер принимает корпус одним запросом до 16 МиБ. `GET /v1/health` возвращает ID
после проверки графа, эмбеддингов и OpenIE. При рестарте с тем же томом и
настройками повторяйте `infer` по сохранённому индексу. Для пересборки
вызовите `python -m natural_rag_evals index`. Сервер очистит каталог перед сборкой.
Серверный адаптер находится в [`engines/hipporag/serve.py`](serve.py).
Монтируйте доверенные индексы, поскольку HippoRAG загружает граф из pickle.

Сквозной тест проверяет собранный образ с общим клиентом и подставным
OpenAI-провайдером.

```bash
NATURAL_RAG_HIPPORAG_IMAGE=natural-rag-hipporag \
  python -m unittest discover -s tests/integration -p test_hipporag_api.py
```
