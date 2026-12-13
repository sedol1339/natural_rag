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
docker build -t natural-rag-hipporag engines/hipporag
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
data=(--dataset-path datasets/bl_tiny --output-dir generated/hippo-http-01)
api=(--url http://127.0.0.1:8082)
"${client[@]}" index "${data[@]}" "${api[@]}"
"${client[@]}" infer "${data[@]}" "${api[@]}"
"${client[@]}" evaluate "${data[@]}" --no-judge
```

Для `POST /v1/index` передавайте `params: {}`. `POST /v1/answer` принимает
необязательный `params.debug`: при `true` ответ включает найденные документы,
их скоры и длительность генерации, которые клиент сохраняет в `<i>.debug.json`.
Сервер принимает корпус одним запросом до 16 МиБ. `GET /v1/health` возвращает ID
после проверки графа, эмбеддингов и OpenIE. При рестарте с тем же томом и
настройками повторяйте `infer` по сохранённому индексу. Для новой сборки
выделите пустой каталог. На незавершённую сборку указывает `manifest.json.tmp`.
Монтируйте доверенные индексы, поскольку HippoRAG загружает граф из pickle.

Для запуска без Docker экспортируйте переменные провайдера и выполните:

```bash
uv sync --project engines/hipporag --python 3.12 --locked
engines/hipporag/.venv/bin/python engines/hipporag/prepare_online.py
engines/hipporag/.venv/bin/python engines/hipporag/serve.py \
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

## CLI для существующих индексов и Каскада

HippoRAG требует отдельного окружения: его пины openai/tiktoken несовместимы с
RAGU и FastGraphRAG. Установка включает большой torch/transformers/vLLM stack и
требует значительного места на диске.

```bash
uv pip install -e . "hipporag==2.0.0a3" "numpy>=1.26,<2" \
  "pandas>=2,<3" "pyarrow==20.0.0" "httpx[socks]"

python engines/hipporag/run_hippo.py \
  --dataset-path datasets/bl_tiny \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --builder-model-name gpt-4o-mini \
  --embedding-model-name text-embedding-3-small \
  --retrieval-top-k 200 \
  --qa-top-k 5
```

`--reason-first` в коротких ответах других движков повторяет формат HippoRAG 2:
короткий Thought перед финальным Answer.

Кластерный пресет GraphRAG-Bench:

```bash
sbatch cascade/hipporag/graphbench_hipporag.sh
```

Перед длинным GPU-прогоном оцените стоимость и риск и выполните smoke на малом
срезе. Общие требования кластера — в
[инструкции Каскада](../../cascade/README.md#настройка-кластера).
