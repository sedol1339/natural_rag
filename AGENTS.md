# AGENTS.md — инструкция для агентов, работающих с natural_rag

Рабочий язык проекта — русский. Это исследовательский фреймворк для
сравнения GraphRAG-движков (RAGU, LightRAG, NanoGraphRAG, FastGraphRAG,
HippoRAG, Wikontic) и безграфовых бейзлайнов на QA-бенчмарках.

`engines/dense` — baseline с точным векторным поиском по чанкам без
генеративной LLM при индексации. `engines/baseline` строит дерево с LLM.

Все команды запускаются из корня репозитория.

## Карта репозитория

| Путь | Назначение |
|---|---|
| `natural_rag/` | Независимый от движков пакет: модели данных (`data.py`), загрузка YAML-датасетов (`dataset.py`), реестр бенчмарков (`benchmarks.py`) |
| `natural_rag_evals/rest_api_rag/` | Общий HTTP-клиент (`client.py`) и HTTP-сервер (`server.py`), оба на стандартной библиотеке |
| `natural_rag_evals/` | CLI для индексации и инференса, атомарная запись артефактов, оценка, отчёты и дашборд |
| `natural_rag_evals/serve_local_models/` | Серверы локальных моделей для прогонов |
| `engines/` | Адаптеры, канонические раннеры, локальные утилиты конкретных движков; организационный каталог, не Python-пакет |
| [`runs/`](runs/README.md) | Список экспериментов, общие Bash-функции запуска и расчёт путей к результатам |
| `examples/` | Запускаемые примеры общего HTTP-клиента |
| `datasets/` | YAML-бенчмарки: `corpus_info.yaml`, `questions.yaml`, `docs/` |
| `notebooks/` | Ноутбуки подготовки BL-корпуса |
| `legacy/` | Исходные вопросы BL до чистки |
| `generated/` | Выводы прогонов (gitignored) в явно заданных каталогах |

Начало работы, датасеты, оценка и отчёты, HTTP-контракт и подключение своего
сервера описаны в корневом README. Запуск и параметры движка описаны в
`engines/<engine>/README.md`, полные списки CLI-флагов доступны через
`--help`. Диагностика прогонов описана в `engines/<engine>/analysis/README.md`,
если у движка есть отдельная инструкция.
`plan.md` служит планом миграции. Рабочие команды поддерживайте в README
и запускаемых примерах.

## Организация движков, импорты и запуск

Точка входа HTTP-сервера каждого движка — `engines/<engine>/serve.py`.
В каталоге движка используйте следующую структуру:

- `components/` — Python-модули, которые использует текущий сервер напрямую
  или через другие модули, включая код построения индекса и ответов.
- `configs/` — подключаемые через `source` Bash-конфиги экспериментов.
- `analysis/` — скрипты и вспомогательные модули для анализа прогонов
  и их артефактов, например для отчётов о качестве поиска.
- `extensions/` — отдельные инструменты за пределами текущего серверного
  пайплайна, например скрипты обучения моделей.

Создавайте эти подкаталоги по мере появления соответствующего кода.
При переносе серверных модулей обновляйте импорты, `Dockerfile` и `.dockerignore`.

`engines/` не является Python-пакетом: не создавайте `engines/__init__.py`, не
используйте импорты `engines.<engine>...` и не добавляйте его в setuptools.
Запускайте файлы по пути, например `python engines/ragu/serve.py`. Внутри
сценария модули движка импортируются без относительных импортов
(`from components.ragu_pipelines import RAGUPipeline` для RAGU).

Общие модули импортируются абсолютно:

```python
from natural_rag_evals.rest_api_rag.client import EngineClient
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer
from natural_rag_evals.utils import atomic_write
```

CLI оценки использует `natural_rag` и `natural_rag_evals.rest_api_rag`. Серверные адаптеры
наследуют `EngineServer` и реализуют `health()`, `build(request)` и
`answer(request)`. Общий код не импортирует конкретные движки.

## Запуск движков и прогон датасетов

Запускайте движок через `engines/<engine>/serve.py`. Для команд
`python -m natural_rag_evals index`, `infer` и `evaluate` указывайте
`--dataset "$DATASET_NAME"` для имени из реестра или `--dataset-path` для каталога.
Команда `evaluate` проверяет ответы LLM-судьёй по рубрикам или эталонам.

Для смоука передайте одинаковый `--limit-docs N` в `index` и `infer`,
а для ограничения числа ответов — `--limit-questions N` в `infer`.

## Как добавить конфиг эксперимента

Сначала прочитайте [инструкцию по запуску](runs/README.md) и
[общие функции](runs/common.sh). Образец —
[конфиг RAGU](engines/ragu/configs/ragu_gigachat_local.sh).
Сверьте флаги, имена переменных и пути внутри контейнера с `serve.py`,
`Dockerfile` и README целевого движка.

1. Создайте `engines/<engine>/configs/<CONFIG_NAME>.sh`. Имя файла без
   расширения `.sh` должно совпадать со значением `CONFIG_NAME`. При `source`
   задайте уникальный для репозитория `CONFIG_NAME` (например,
   `ragu_gigachat_local`) и определите функцию `run_rest_api`. Запускайте
   процессы только при вызове функции. Используйте `local` для её переменных,
   чтобы настройки не переходили в следующий эксперимент в том же сеансе Bash.
2. В `run_rest_api` вызовите `prepare_rest_api "$image"`, запустите нужные
   модели и завершите функцию вызовом `start_engine` с аргументами сервера.
   Возвращайте ошибки промежуточных шагов через `|| return`, в том числе
   при ручном запуске без `set -e`.
   - Для локальных моделей требуйте непустую переменную окружения `MODELS_DIR`
     с путём к каталогу моделей. Для пары моделей вызовите `check_vllm` до
     `prepare_rest_api`, затем `start_vllm` для каждой модели после подготовки.
     Используйте общий для этих процессов и контейнера одноразовый ключ.
   - Для моделей в OpenRouter пропустите проверки и запуск vLLM. Задайте
     base URL в конфиге и передайте ключ из окружения через
     `OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" start_engine …`.
     Не сохраняйте ключи в конфиге и не передавайте их в аргументах сервера.
3. Модели и параметры индексации и поиска задавайте при старте контейнера.
   У RAGU это JSON-аргументы `--index-params` и `--query-params`. Если
   целевой сервер принимает настройки только в HTTP-запросе, добавьте
   серверные значения по умолчанию с проверкой при старте. Явные параметры
   запроса должны сохранять приоритет.
4. Переиспользуйте общие функции для Docker, ожидания готовности API на
   `127.0.0.1:8080`, остановки через `stop_rest_api` и очистки при ошибке.
   Общую для движков логику поддерживайте в `runs/common.sh`.

В [runs/all_experiments.sh](runs/all_experiments.sh) оставляйте этапы
отдельными командами, которые можно выполнить вручную. Подключите
`runs/common.sh` один раз. В каждом блоке задайте `DATASET_NAME`, подключите
конфиг движка, затем [runs/set_paths.sh](runs/set_paths.sh). Вызовите
`run_rest_api`, `index`, `infer`, `stop_rest_api` и только затем `evaluate`
с общими `JUDGE_ARGS`. `POST /v1/index` очищает содержимое каталога индекса
перед новой сборкой. Для работы с готовым индексом запускайте `infer` сразу.

Пути вычисляет `set_paths.sh` относительно `generated/$DATASET_NAME/$CONFIG_NAME`.
Индекс храните в `INDEX_DIR` (`/index` в контейнере), кэш, логи и временные
файлы движка — в отдельном `WORK_DIR` (`/work`). Оба каталога сохраняются
после остановки. Для `infer` и `evaluate` передавайте `--answers "$ANSWERS_DIR"`,
для отчёта — `--out "$EVAL_DIR"` (файл `eval_results.json`). `infer` заменяет
содержимое каталога ответов, а `evaluate` заменяет отчёт. Для сохранения
результатов нескольких вариантов задавайте разные `CONFIG_NAME`.

## Как записать HTTP-запросы к моделям

В прогоне `bl_tiny/ragu_gigachat_local` запросы к локальным vLLM записывались
через `mitmdump` в режиме reverse proxy. Запускайте его на хосте Docker.
На Yandex Cloud используйте `$HOME/.local/bin/mitmdump`. Если его ещё нет,
установите через `$HOME/.local/bin/uv tool install mitmproxy`.
Подключение CA в `runs/common.sh` управляет доверием к TLS. Запись включается
отдельным запуском прокси и настройкой адресов клиентов.

В рабочем каталоге записи сохраните следующий аддон как `log_requests.py`.
Он запоминает фазу при получении запроса и пишет файл при получении ответа
или при сетевой ошибке. Заголовки, в том числе `Authorization`, в файл
не записываются.

```python
import gzip
import json
import os
from pathlib import Path
from time import time
from uuid import uuid4

root = Path(os.environ["RAG_LOG_ROOT"])
phase_file = Path(os.environ["RAG_PHASE_FILE"])


def body(message):
    text = message.get_text(strict=False)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def request(flow):
    flow.metadata["rag_phase"] = phase_file.read_text().strip()


def response(flow):
    phase = flow.metadata.get("rag_phase")
    if phase not in {"index", "infer"}:
        return
    started = flow.request.timestamp_start
    reply = flow.response
    record = {
        "phase": phase,
        "started_at": started,
        "duration_ms": round((time() - started) * 1000, 3),
        "upstream": flow.request.pretty_url,
        "request": {"method": flow.request.method, "body": body(flow.request)},
        "response": (
            {"status_code": reply.status_code, "body": body(reply)}
            if reply is not None else None
        ),
        "error": flow.error.msg if flow.error else None,
    }
    output = root / f"requests_{phase}" / "raw"
    target = output / f"{int(started * 1_000_000)}-{uuid4().hex}.json.gz"
    staging = target.with_suffix(".tmp")
    with gzip.open(staging, "wt", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False)
    staging.replace(target)


error = response
```

Для RAGU на Yandex Cloud запустите команды из корня репозитория в отдельном
Bash-сеансе. Укажите в `job_dir` абсолютный путь к каталогу с аддоном.
При других портах поменяйте пары upstream/listen и адреса клиентов.

```bash
set -e
job_dir=/absolute/path/to/recorder
export MODELS_DIR=/mnt/rag-data/models
export VLLM_BIN="$HOME/.local/bin/vllm"
source .venv/bin/activate
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/ragu/configs/ragu_gigachat_local.sh
source runs/set_paths.sh

export RAG_LOG_ROOT="$PWD/$OUTPUT_DIR"
export RAG_PHASE_FILE="$job_dir/phase"
umask 077
mkdir -p "$RAG_LOG_ROOT"/requests_{index,infer}/raw
printf 'startup\n' > "$RAG_PHASE_FILE"
"$HOME/.local/bin/mitmdump" --listen-host 127.0.0.1 \
  --mode reverse:http://127.0.0.1:8000@18000 \
  --mode reverse:http://127.0.0.1:8002@18002 \
  --set "confdir=$job_dir/mitmproxy" --set flow_detail=0 \
  -s "$job_dir/log_requests.py" > "$OUTPUT_DIR/mitmdump.log" 2>&1 &
proxy_pid=$!
trap 'kill "$proxy_pid" 2>/dev/null || true' EXIT
for port in 18000 18002; do
  for ((attempt=0; attempt<50; attempt++)); do
    kill -0 "$proxy_pid"
    if ( : > "/dev/tcp/127.0.0.1/$port" ) 2>/dev/null; then break; fi
    sleep 0.2
  done
  (( attempt < 50 )) || { tail "$OUTPUT_DIR/mitmdump.log"; exit 1; }
done

(
  eval "$(declare -f start_engine | sed '1s/start_engine/start_engine_direct/')"
  start_engine() {
    local -a args=()
    while (( $# )); do
      case $1 in
        --openai-base-url) args+=("$1" http://127.0.0.1:18000/v1); shift 2 ;;
        --embed-base-url) args+=("$1" http://127.0.0.1:18002/v1); shift 2 ;;
        *) args+=("$1"); shift ;;
      esac
    done
    start_engine_direct "${args[@]}"
  }
  LLM_PORT=8000 EMBEDDING_PORT=8002 run_rest_api
  printf 'index\n' > "$RAG_PHASE_FILE"
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  printf 'infer\n' > "$RAG_PHASE_FILE"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
)
```

Записи лежат рядом с индексом в `requests_index/raw/` и
`requests_infer/raw/`. Ранние прогоны могли сохранять `*.json.gz` прямо
в `requests_index/` и `requests_infer/`. Для проверки откройте один файл
через `gzip -dc "$file" | python -m json.tool`. Для диагностики запуска
прокси используйте `tail -f "$OUTPUT_DIR/mitmdump.log"`. Переносите
каталоги запросов вместе с остальными артефактами прогона.

Этот вариант записывает два явно заданных локальных upstream. Запускайте
`evaluate` отдельно штатной командой через VPN-прокси Yandex Cloud.
Запросы судьи к OpenRouter в эти логи не попадают.

## Как найти готовые результаты

Ищите `generated/` в корне репозитория на машине, где выполнялся прогон.
Файлы в нём исключены из Git. В каталоге `generated/<датасет>/<конфиг>/`
каждый этап создаёт свой пустой флаг после успешной записи результатов.
При повторном запуске этап удаляет свой прежний флаг и начинает с нуля.

| Этап | Флаг | Где лежит результат |
|---|---|---|
| `index` | `index/.done` | `index/` |
| `infer` | `answers/.done` | `answers/<номер>.txt` и файлы контекста |
| `evaluate` | `eval_results.json.done` | `eval_results.json` |

Для быстрой проверки отдельной стадии используйте `test -f` с путём к её
флагу. Для поиска всех завершённых стадий из корня репозитория выполните

```bash
find generated -maxdepth 4 -type f \( -path '*/index/.done' -o -path '*/answers/.done' -o -name 'eval_results.json.done' \) | sort
```

Чтобы вывести каталоги с флагами всех трёх стадий, выполните

```bash
for run in generated/*/*; do
    if [[ -f $run/index/.done && -f $run/answers/.done && -f $run/eval_results.json.done ]]; then
        printf '%s\n' "$run"
    fi
done
```

Флаг относится к последнему успешному запуску своей стадии. После пересборки
индекса заново выполните `infer` и `evaluate`, чтобы отчёт соответствовал
новому индексу. У прогонов, выполненных до появления флагов, ищите сохранённые
отчёты командой `find generated -mindepth 3 -maxdepth 3 -type f -name eval_results.json`.
Для таких прогонов готовность стадий проверяйте по самим артефактам.

## Бенчмарки

Реестр — `natural_rag/benchmarks.py` (имя → путь, язык, количества,
флаги). Таблицу выводит `python -m natural_rag.benchmarks`. Загрузка датасета:
`RAGDataset.load_from_dir(path)` — YAML-каталог с `corpus_info.yaml`,
`questions.yaml` и `docs/`.

## Установка

Python ≥3.12. Корневой `uv sync --locked` ставит HTTP-клиент, работу с
датасетами. Extras `judge`, `dashboard` и `notebooks` устанавливаются по задаче.

На VPS общий кэш uv находится в `/home/oleg/.cache/uv`. В файловой песочнице
Codex он доступен только для чтения. Если команда использует этот кэш
(`uv sync`, `uv run`, `uv python list --only-installed`), запускайте её сразу
с `sandbox_permissions: "require_escalated"`. Даже при `--offline` uv
создаёт временные файлы и блокировки в кэше. Если все зависимости уже в кэше,
используйте `--offline`, чтобы не обращаться к сети.

Держите окружения движков отдельно. У HTTP-серверов собственные lock-файлы,
инструкции по запуску лежат в README движков. При прямом запуске
`serve.py` в отдельном окружении добавьте корень репозитория в `PYTHONPATH`.
Для Docker передавайте `--build-context rest_api_rag=./natural_rag_evals/rest_api_rag`.
У FastGraphRAG, HippoRAG и RAGU разные пины openai/tiktoken.

HTTP-сервер RAGU использует ревизию decision-model форка из
`engines/ragu/uv.lock`. Команды установки — в `engines/ragu/README.md`.

## Нормы работы

- **Перед длинным прогоном**: назвать цену в GPU-часах и риск; смоук на
  bl_tiny обязателен.
- **Preflight до платных ответов**: сначала проверить бандл/индекс и префиксы
  без API, затем подобрать безопасный hop depth, затем запускать генерацию.
  Порядок и команды — в `engines/wikontic/analysis/README.md`.
- **CRLF**: `.gitattributes` держит LF для `*.sh`.
- **Ответственный LLM-ответчик один на все движки** (gpt-4o-mini),
  судья — другой (gemini-3-flash-preview): так изолируется качество
  построения графа.
- **Проверки кода без счёта**: `python -m unittest discover -s tests/smoke`.
  Smoke-тесты поднимают локальные HTTP-серверы на `127.0.0.1`. В сетевой
  песочнице Codex запускайте эту команду сразу с
  `sandbox_permissions: "require_escalated"`, иначе открытие сокета может
  завершиться с `PermissionError: [Errno 1] Operation not permitted`.

## Типичные ошибки

- **openai ≥3 ломает любой RAGU** (0.0.3 и dev): у RAGU в logger.py хак
  `openai._utils._logs.httpx_logger`, удалённый в openai 3. Пин
  `openai>=2.32,<3` для сервера задан в `engines/ragu/pyproject.toml`.
- **vLLM/transformers**: transformers ≥5 ломает конфиг GigaChat
  (пин `>=4.40,<5` в `engines/wikontic/pyproject.toml`);
  `VLLM_USE_FLASHINFER_SAMPLER=0` при CUDA 11.
- **Несовместимые окружения**: ошибки openai/tiktoken после установки второго
  движка обычно означают, что FastGraphRAG или HippoRAG поставлены в общее
  окружение. Пересоберите отдельные окружения по `pyproject.toml`.
- **Точка в имени модели → имя Qdrant-коллекции**: см. `sanitize_prefix`
  (`engines/wikontic/components/wikontic_prefix.py`).
- **Молчаливая потеря документов**: следить за `NO TRIPLETS STORED` и
  `empty_docs` (`engines/wikontic/components/graph_health.py`).
- **Пустые ответы по вывезенному Wikontic-индексу**: до API запустить
  `validate_index.py` и `measure_hop_depth.py`, затем проверьте состояние
  `ready` в `GET /v1/health`.
