# FastGraphRAG

## HTTP-сервер

Из корня репозитория соберите образ и запустите сервер с пустым каталогом
индекса. В `$HOME/.config/natural-rag/fast-graphrag.env` задайте
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`, `EMBED_MODEL` и
`EMBEDDING_DIM`. При отдельном эмбеддере укажите `EMBED_BASE_URL`. Адреса
провайдеров должны быть доступны из контейнера.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-fast-graphrag engines/fast_graphrag
run=generated/fast-http-01
index="$PWD/$run/bl_tiny/index"
mkdir -p "$index"
docker run --rm --name natural-rag-fast-graphrag \
  --env-file "$HOME/.config/natural-rag/fast-graphrag.env" \
  -p 127.0.0.1:8081:8080 -v "$index:/index" natural-rag-fast-graphrag
```

Из другого терминала, в окружении клиента запустите команды из корня
репозитория.

```bash
client=(python -m natural_rag_evals)
data=(--dataset-path datasets/bl_tiny)
answers=generated/fast-http-01/bl_tiny/answers
api=(--url http://127.0.0.1:8081)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers"
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/fast-http-01/bl_tiny/eval_results.json
```

- `GET /v1/health` возвращает `empty` или `ready`. В `ready` сервер
  возвращает ID индекса, версию FastGraphRAG и отпечаток корпуса.
- `POST /v1/index` принимает корпус одним запросом до 16 МиБ, `params: {}`
  и необязательное поле `agent_description`. Движок сохраняет описание
  в манифесте и добавляет его в системные промпты при извлечении сущностей
  из вопроса и генерации ответа.
- `POST /v1/answer` принимает ID индекса, вопрос и необязательный
  `params.debug`. При `true` возвращаются найденные фрагменты с ID чанка и
  скором, а также длительность ответа. Клиент пишет их в `<i>.debug.json`.

Для повторного использования индекса запустите сервер с тем же томом,
версиями и настройками моделей. Выполните `infer` без `index`.
Незавершённая сборка оставляет `manifest.json.tmp`. Для новой сборки выделите
другой пустой каталог. Индексы без HTTP-манифеста пересоберите в новом каталоге через
`python -m natural_rag_evals index`.
FastGraphRAG загружает файлы pickle, поэтому монтируйте только доверенные
индексы.

На Linux сервер также запускается в изолированном окружении Python 3.12.
Перед запуском экспортируйте те же переменные провайдера.

```bash
uv sync --project engines/fast_graphrag --python 3.12 --locked
PYTHONPATH=. engines/fast_graphrag/.venv/bin/python engines/fast_graphrag/serve.py \
  --index-dir "$PWD/generated/fast-http-01/bl_tiny/index" --port 8081
```

Сквозной тест использует общий клиент и локальный провайдер с фиксированными
ответами. По умолчанию тест запускает сервер из `engines/fast_graphrag/.venv`.
Для проверки Docker на Linux задайте `NATURAL_RAG_FAST_GRAPHRAG_IMAGE=natural-rag-fast-graphrag`.

```bash
python -m unittest discover -s tests/integration -p test_fast_graphrag_api.py
```

Для сборки `hnswlib` на Ubuntu/Debian могут понадобиться
`python3-dev build-essential`.
