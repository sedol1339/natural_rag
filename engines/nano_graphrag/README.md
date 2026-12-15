# NanoGraphRAG

## HTTP-сервер

В env-файле задайте `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`,
`EMBED_MODEL` и `EMBEDDING_DIM`. Для отдельного адреса эмбеддера задайте
`EMBED_BASE_URL`. Адреса провайдеров должны быть доступны из контейнера.
Из корня репозитория запустите сервер с пустым каталогом индекса.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-nano-graphrag engines/nano_graphrag
run=generated/nano-http-01
index="$PWD/$run/bl_tiny/index"
mkdir -p "$index"
docker run --rm --name natural-rag-nano-graphrag \
  --env-file "$HOME/.config/natural-rag/nano-graphrag.env" \
  -p 127.0.0.1:8083:8080 -v "$index:/index" natural-rag-nano-graphrag
```

В другом терминале запустите общий клиент.

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path datasets/bl_tiny)
answers=generated/nano-http-01/bl_tiny/answers
api=(--url http://127.0.0.1:8083)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params '{"query_mode":"naive"}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/nano-http-01/bl_tiny/eval_results.json
```

- `GET /v1/health` возвращает `empty` или `ready`. В состоянии `ready` ответ
  включает ID, версию движка и отпечаток корпуса.
- `POST /v1/index` принимает один запрос до 16 МиБ с `params: {}`
  и необязательным полем `agent_description`. Движок сохраняет описание
  в манифесте и добавляет его в системные промпты при ответе.
- `POST /v1/answer` принимает ID, вопрос и необязательные параметры
  `query_mode` (`naive` по умолчанию, `local` или `global`) и `debug`.
  Все три режима используют один серверный индекс. При `debug=true` сервер
  возвращает доступный retrieval-контекст и длительность, а клиент сохраняет
  их в `answers/<i>.debug.json`.

Для повторного использования индекса запустите сервер с тем же томом,
версией движка и настройками моделей, затем выполните `infer`.
Незавершённая сборка оставляет `manifest.json.tmp`. Для новой сборки
выделите пустой каталог. Индексы без HTTP-манифеста пересоберите в новом каталоге через
`python -m natural_rag_evals index`.

Для запуска без Docker используйте изолированное окружение Python 3.12
и экспортируйте переменные провайдера.

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venv/nano-graphrag" \
  uv sync --project engines/nano_graphrag --python 3.12 --locked
PYTHONPATH=. .venv/nano-graphrag/bin/python engines/nano_graphrag/serve.py \
  --index-dir "$PWD/generated/nano-http-01/bl_tiny/index" --port 8083
```

При первом локальном индексировании `tiktoken` скачивает словарь
`o200k_base`. В Docker словарь загружается при сборке образа.
Для установки `hnswlib` из исходников нужны компилятор C++ и заголовки Python.

Сквозной тест использует общий клиент и локальный OpenAI-совместимый
провайдер с фиксированными ответами. Для Docker задайте
`NATURAL_RAG_NANO_GRAPHRAG_IMAGE=natural-rag-nano-graphrag`.

```bash
python -m unittest discover -s tests/integration -p test_nano_graphrag_api.py
```
