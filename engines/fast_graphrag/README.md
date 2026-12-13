# FastGraphRAG

## HTTP-сервер

Из корня репозитория соберите образ и запустите сервер с пустым каталогом
индекса. В `$HOME/.config/natural-rag/fast-graphrag.env` задайте
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`, `EMBED_MODEL` и
`EMBEDDING_DIM`. При отдельном эмбеддере укажите `EMBED_BASE_URL`. Адреса
провайдеров должны быть доступны из контейнера.

```bash
docker build -t natural-rag-fast-graphrag engines/fast_graphrag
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
data=(--dataset-path datasets/bl_tiny --output-dir generated/fast-http-01)
api=(--url http://127.0.0.1:8081)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}"
"${client[@]}" evaluate "${data[@]}" --no-judge
```

- `GET /v1/health` возвращает `empty` или `ready`. В `ready` сервер
  возвращает ID индекса, версию FastGraphRAG и отпечаток корпуса.
- `POST /v1/index` принимает корпус одним запросом до 16 МиБ и `params: {}`.
- `POST /v1/answer` принимает ID индекса, вопрос и необязательный
  `params.debug`. При `true` возвращаются найденные фрагменты с ID чанка и
  скором, а также длительность ответа. Клиент пишет их в `<i>.debug.json`.

Для повторного использования индекса запустите сервер с тем же томом,
версиями и настройками моделей. Выполните `infer` без `index`.
Незавершённая сборка оставляет `manifest.json.tmp`. Для новой сборки выделите
другой пустой каталог. Старые индексы открываются через CLI ниже.
FastGraphRAG загружает файлы pickle, поэтому монтируйте только доверенные
индексы.

На Linux сервер также запускается в изолированном окружении Python 3.12.
Перед запуском экспортируйте те же переменные провайдера.

```bash
uv sync --project engines/fast_graphrag --python 3.12 --locked
engines/fast_graphrag/.venv/bin/python engines/fast_graphrag/serve.py \
  --index-dir "$PWD/generated/fast-http-01/bl_tiny/index" --port 8081
```

Сквозной тест использует общий клиент и локальный провайдер с фиксированными
ответами. По умолчанию тест запускает сервер из `engines/fast_graphrag/.venv`.
Для проверки Docker на Linux задайте `NATURAL_RAG_FAST_GRAPHRAG_IMAGE=natural-rag-fast-graphrag`.

```bash
python -m unittest discover -s tests/integration -p test_fast_graphrag_api.py
```

## CLI для существующих индексов и Каскада

FastGraphRAG требует отдельного окружения: его пины openai/tiktoken конфликтуют
с RAGU и HippoRAG. Lock-файл движка также фиксирует совместимый sentencepiece.

```bash
uv sync --project engines/fast_graphrag --python 3.12 --locked
uv pip install --python engines/fast_graphrag/.venv/bin/python -e . "httpx[socks]"

engines/fast_graphrag/.venv/bin/python engines/fast_graphrag/fast_graphrag_run.py \
  --dataset-path datasets/bl_tiny \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model Qwen2.5-14B-Instruct \
  --embed-model gte-multilingual-base \
  --embedding-dim 768
```

Для сборки `hnswlib` на Ubuntu/Debian могут понадобиться
`python3-dev build-essential`.

Кластерный запуск CLI с оценкой ответов судьёй выполняется из корня проекта.

```bash
sbatch --export=ALL,DATASET_NAME=bl_tiny \
  cascade/fast_graphrag/run_cli.sh
```

Перед длинным GPU-прогоном оцените стоимость и выполните smoke. См.
[общую кластерную инструкцию](../../cascade/README.md).
