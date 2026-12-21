# NanoGraphRAG

## HTTP-сервер

В env-файле задайте `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`,
`EMBED_MODEL` и `EMBEDDING_DIM`. Для отдельного адреса эмбеддера задайте
`EMBED_BASE_URL`. Адреса провайдеров должны быть доступны из контейнера.
В конфиге `nano_graphrag` включён `--vllm-embedding-truncation`: vLLM обрезает
длинные входы эмбеддера справа до лимита контекста модели.
Из корня репозитория запустите сервер с пустым каталогом индекса.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag \
  --build-context retrieval=./engines/shared/components/retrieval -t natural-rag-nano-graphrag engines/nano_graphrag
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
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params '{"query_mode":"local"}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/nano-http-01/bl_tiny/evals
```

- `GET /v1/health` возвращает `empty` или `ready`. В состоянии `ready` ответ
  включает ID, версию движка и отпечаток корпуса.
- `POST /v1/index` принимает один запрос до 16 МиБ с `params: {}`
  и необязательным полем `agent_description`. Движок сохраняет описание
  в манифесте и добавляет его в системные промпты при ответе.
- `POST /v1/answer` принимает ID, вопрос и необязательные параметры
  `query_mode` (`local` по умолчанию, `naive` или `global`) и `debug`.
  Все три режима используют один серверный индекс. Серверный режим по
  умолчанию задаёт `--query-mode`; параметр запроса имеет приоритет. При `debug=true` сервер
  возвращает доступный retrieval-контекст и длительность, а клиент сохраняет
  их в поле `extra` файла `answers/<i>.json`.

Для повторного использования индекса запустите сервер с тем же томом,
версией движка и настройками моделей, затем выполните `infer`.
Для пересборки вызовите `python -m natural_rag_evals index`.
Сервер очистит каталог перед сборкой.
Серверный адаптер находится в [`engines/nano_graphrag/serve.py`](serve.py).

Словарь `o200k_base` загружается при сборке образа.

Сквозной тест проверяет собранный образ с общим клиентом и локальным
OpenAI-совместимым провайдером с фиксированными ответами.

```bash
NATURAL_RAG_NANO_GRAPHRAG_IMAGE=natural-rag-nano-graphrag \
  python -m unittest discover -s tests/integration -p test_nano_graphrag_api.py
```

## Инференс с комбинированным ретривом

Конфиг `nano_graphrag_comb` использует готовые индексы `plain`, `dense_512`,
`bm25` и `nano_graphrag` одного датасета. Dense и BM25-поиск с RRF
возвращают до 30 кандидатов, Qwen3-Reranker-0.6B отбирает 10 пассажей.
Пассажи добавляются в пользовательский промпт LLM вместе с исходным вопросом.
NanoGraphRAG выполняет поиск в штатном режиме `local` (или в явно заданном
режиме `query_mode`). Пассажи сохраняются в `extra.context` ответа.

```bash
runs/all_experiments.sh nano_graphrag_comb bl_medium
```

## Глобальный поиск

Конфиг `nano_graphrag_global` использует готовый индекс `nano_graphrag` и
режим `global` с map-reduce по саммари сообществ. Кэш LLM отключён
для работы с готовым индексом в режиме read-only.

```bash
runs/all_experiments.sh nano_graphrag_global bl_medium
```

## Визуализация графа эксперимента

`analysis/render_graph.py` читает `index/storage/graph_chunk_entity_relation.graphml`
и строит SVG с силовой укладкой Graphviz (`sfdp`). Размер узла зависит от
числа соседей, подписи видны у самых связных узлов. При наведении доступны
названия всех сущностей и текстовые описания отношений. Связи отображаются
без стрелок, поскольку NanoGraphRAG сохраняет неориентированный граф.

Для запуска нужны NetworkX (входит в зависимости окружения NanoGraphRAG) и Graphviz.

```bash
sudo apt-get install graphviz
engines/nano_graphrag/.venv/bin/python engines/nano_graphrag/analysis/render_graph.py \
  --index-dir generated/bl_medium/nano_graphrag/index
```

Результат сохраняется в `graph.svg` рядом с `index/`. Параметр `--output`
задаёт другой путь, `--labels` управляет числом подписей (по умолчанию 30).
