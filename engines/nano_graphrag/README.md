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

Словарь `o200k_base` загружается при сборке образа.

Сквозной тест проверяет собранный образ с общим клиентом и локальным
OpenAI-совместимым провайдером с фиксированными ответами.

```bash
NATURAL_RAG_NANO_GRAPHRAG_IMAGE=natural-rag-nano-graphrag \
  python -m unittest discover -s tests/integration -p test_nano_graphrag_api.py
```
