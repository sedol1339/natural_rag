# Baseline

Безграфовый tree-structured RAG. Для новых прогонов используйте HTTP-сервер
и общий клиент. CLI сохранён для существующих доверенных `entries.pkl` и
исследовательских запусков:

## CLI для существующих индексов

```bash
python engines/baseline/baseline_run.py \
  --dataset-path datasets/bl_medium \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model mistralai/mistral-medium-3
```

Установка CLI в отдельном активированном окружении:

```bash
uv pip install -e . -r engines/baseline/requirements-cli.txt
```

Baseline зависит от внешнего пакета `ragu.models.llm.LLM` и `diskcache`, но не
импортирует адаптер RAGU из соседнего каталога движков. Построение дерева,
vector index, routines и prompts находятся рядом с раннером.

По умолчанию CLI строит индекс и отвечает на вопросы. `--no-answer`
выполняет только сборку. `--no-build-index --answer` открывает созданный
текущим CLI файл `<output-dir>/<dataset>/index/entries.pkl` и восстанавливает
векторный поиск из сохранённых записей. Загружайте только доверенные файлы pickle,
поскольку их десериализация может выполнять код. Ответ и использованные записи
сохраняются в `answers/<номер>.txt` и `answers/<номер>.context.json`.

Общие флаги, раскладка ответов и оценка описаны в
[natural_rag_evals/README.md](../../natural_rag_evals/README.md).

## HTTP-сервер

Для сервера зафиксированы Python 3.12 и CPU-окружение Linux x86_64.
Запуск из корня репозитория после задания `OPENAI_API_KEY`:

```bash
uv sync --project engines/baseline --locked --no-dev --python 3.12
PYTHONPATH=. engines/baseline/.venv/bin/python engines/baseline/serve.py \
  --index-dir generated/baseline-http/bl_tiny/index
```

Для первого локального запуска нужен доступ к Hugging Face или кэш
зафиксированной ревизии `sentence-transformers/all-MiniLM-L6-v2`. После
загрузки модели можно задать `HF_HUB_OFFLINE=1`. В Docker модель скачивается
при сборке образа.

```bash
docker build --build-context rest_api_rag=./rest_api_rag -t natural-rag-baseline engines/baseline
index="$PWD/generated/baseline-http/bl_tiny/index"
mkdir -p "$index"
docker run --rm --env-file .env.baseline -p 127.0.0.1:8080:8080 \
  -v "$index:/index" natural-rag-baseline
```

Сервер принимает `OPENAI_BASE_URL` и `OPENAI_API_KEY`, `LLM_MODEL` для
сборки дерева (по умолчанию `mistralai/mistral-medium-3`),
`ANSWER_MODEL` для ответов (по умолчанию `gpt-4o-mini`) и
`MAX_COMPLETION_TOKENS` для обоих вызовов. Модель сборки должна
поддерживать структурированные ответы по JSON Schema.

Во втором терминале проверьте состояние индекса. После сборки ожидается
`state=ready`.

```bash
curl -fsS http://127.0.0.1:8080/v1/health
```

Затем запустите клиент.

```bash
data=(--dataset-path datasets/bl_tiny)
answers=generated/baseline-http/bl_tiny/answers
api=(--url http://127.0.0.1:8080)
python -m natural_rag_evals index "${data[@]}" "${api[@]}"
python -m natural_rag_evals infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params '{"top_k":5}'
python -m natural_rag_evals evaluate "${data[@]}" --answers-dir "$answers" --out generated/baseline-http/bl_tiny/eval_results.json
```

Для `POST /v1/index` передаётся пустой объект параметров. `POST /v1/answer`
принимает целый положительный `top_k` (по умолчанию 5) и необязательный
`debug`. Клиент сохраняет контекст с записями дерева и скорами совпадений;
при `debug=true` те же записи, скоры и длительность также попадают в
`answers/<i>.debug.json`. При перезапуске с тем же каталогом
сервер читает `index.json`, сохраняет ID и заново вычисляет эмбеддинги
записей. Для доверенных `entries.pkl` используйте CLI с
`--no-build-index`. Если сборка прервалась и остался `index.json.tmp`,
для повторного прогона укажите новый пустой каталог.
