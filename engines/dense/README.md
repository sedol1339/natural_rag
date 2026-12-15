# Dense RAG

Безграфовый бейзлайн для QA. Движок разбивает исходный текст на окна по 512
токенов `cl100k_base` с перекрытием 64, добавляет заголовок к тексту для
эмбеддинга и отправляет чанки батчами по 32. При запросе NumPy вычисляет
точный cosine similarity с каждым чанком. Генератор получает первые 10
фрагментов по умолчанию. Индексация выполняется без генеративной LLM.

## Запуск

Команды выполняются из корня репозитория на Linux. Для первого вызова
индексации tiktoken загружает словарь `cl100k_base`. Для офлайн-запуска
заранее заполните кэш tiktoken в том же окружении.

```bash
uv sync --project engines/dense --locked --python 3.13
PYTHONPATH=. engines/dense/.venv/bin/python engines/dense/serve.py \
  --index-dir generated/dense/bl_tiny/openai
```

По умолчанию обе модели используют OpenAI API и `OPENAI_API_KEY`.
Эмбеддер — `text-embedding-3-small`, генератор — `gpt-4o-mini`.

### Локальные модели

Запустите локальный сервер эмбеддингов в отдельном окружении с
`sentence-transformers` и `torch` либо используйте другой совместимый
сервер. Для Qwen3 нужен `transformers>=4.51`.

```bash
python natural_rag_evals/serve_local_models/serve_embedder.py \
  --model Qwen/Qwen3-Embedding-0.6B \
  --served-model-name Qwen/Qwen3-Embedding-0.6B \
  --port 8002
```

Для сравнения с GraphRAG оставьте `OPENAI_API_KEY` и общий генератор
`gpt-4o-mini`. Укажите отдельный каталог для локальных эмбеддингов.

```bash
EMBED_BASE_URL=http://127.0.0.1:8002/v1 EMBED_API_KEY=local \
EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B \
PYTHONPATH=. engines/dense/.venv/bin/python engines/dense/serve.py \
  --index-dir generated/dense/bl_tiny/qwen
```

Для полностью локального режима укажите также `OPENAI_BASE_URL` (например,
`http://127.0.0.1:11434/v1` для Ollama), `OPENAI_API_KEY` (для Ollama
подойдёт `local`) и `ANSWER_MODEL` с именем установленной модели.
Для Qwen3-Embedding движок автоматически добавляет инструкцию к запросу.
Её можно переопределить через `EMBED_QUERY_PREFIX`, например для сервера,
который сам добавляет префикс, передайте пустую строку.

### Прогон

Во втором терминале, с корневым окружением проекта:

```bash
data=(--dataset-path datasets/bl_tiny)
api=(--url http://127.0.0.1:8080)
python -m natural_rag_evals index "${data[@]}" "${api[@]}"
python -m natural_rag_evals infer "${data[@]}" "${api[@]}" \
  --answers-dir generated/dense/bl_tiny/answers --params '{"top_k":10}'
```

`GET /v1/health` сообщает о состоянии индекса. После сборки в каталоге
хранятся нормализованные векторы `float32`, тексты чанков с ID исходных
документов и манифест. Перезапуск с тем же каталогом загружает векторы без
повторного эмбеддинга. При смене эмбеддера, его адреса, префикса или
параметров разбиения укажите новый каталог индекса. `--chunk-size` и
`--chunk-overlap` задают окно исходного текста в токенах до добавления
заголовка к эмбеддингу. Если аварийное завершение оставило `index.tmp`,
повторите сборку в новом пустом каталоге.

`POST /v1/index` принимает `params: {}` и необязательное поле
`agent_description`. Движок сохраняет описание в индексе и добавляет его
в системный промпт при генерации ответа. Параметры `POST /v1/answer` —
`top_k` и `debug`. Контекст содержит фрагменты, их заголовки, ID документов
и cosine scores. При `debug=true` клиент сохраняет время ответа отдельно.
