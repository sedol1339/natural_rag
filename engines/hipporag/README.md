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
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/hippo-http-01/bl_tiny/eval_results.json
```

Для `POST /v1/index` передавайте `params: {}` и при необходимости
`agent_description`. Движок сохраняет описание в манифесте и добавляет
его в системные промпты при фильтрации фактов и генерации ответа.
`POST /v1/answer` принимает
необязательный `params.debug`: при `true` ответ включает найденные документы,
их скоры и длительность генерации, которые клиент сохраняет в `<i>.debug.json`.
Сервер принимает корпус одним запросом до 16 МиБ. `GET /v1/health` возвращает ID
после проверки графа, эмбеддингов и OpenIE. При рестарте с тем же томом и
настройками повторяйте `infer` по сохранённому индексу. Для новой сборки
выделите пустой каталог. На незавершённую сборку указывает `manifest.json.tmp`.
Индексы без HTTP-манифеста пересоберите в новом каталоге через
`python -m natural_rag_evals index`.
Монтируйте доверенные индексы, поскольку HippoRAG загружает граф из pickle.

Для запуска без Docker экспортируйте переменные провайдера и выполните:

```bash
uv sync --project engines/hipporag --python 3.12 --locked
engines/hipporag/.venv/bin/python engines/hipporag/components/prepare_online.py
PYTHONPATH=. engines/hipporag/.venv/bin/python engines/hipporag/serve.py \
  --index-dir "$PWD/generated/hippo-http-01/bl_tiny/index" --port 8082
```

После переустановки окружения повторите `prepare_online.py`. Эта команда
переносит импорты vLLM и GritLM в соответствующие ветки upstream и включает
разбор литералов в ответах OpenIE и сохранённых фактах.

Сквозной тест использует общий клиент и подставной OpenAI-провайдер.
По умолчанию тест запускает сервер из `engines/hipporag/.venv`. Чтобы
проверить образ, задайте `NATURAL_RAG_HIPPORAG_IMAGE=natural-rag-hipporag`.

```bash
python -m unittest discover -s tests/integration -p test_hipporag_api.py
```
