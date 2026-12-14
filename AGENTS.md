# AGENTS.md — инструкция для агентов, работающих с natural_rag

Рабочий язык проекта — русский. Это исследовательский фреймворк для
сравнения GraphRAG-движков (RAGU, LightRAG, NanoGraphRAG, FastGraphRAG,
HippoRAG, Wikontic + безграфовый baseline) на QA-бенчмарках.

Все команды запускаются из корня репозитория.

## Карта репозитория

| Путь | Назначение |
|---|---|
| `natural_rag/` | Независимый от движков пакет: модели данных (`data.py`), загрузка YAML-датасетов (`dataset.py`), реестр бенчмарков (`benchmarks.py`), дашборд |
| `rest_api_rag/` | Общий HTTP-клиент (`client.py`) и HTTP-сервер (`server.py`), оба на стандартной библиотеке |
| `natural_rag_evals/` | CLI для индексации и инференса, атомарная запись артефактов, оценка и отчёты |
| `engines/` | Адаптеры, канонические раннеры, локальные утилиты конкретных движков; организационный каталог, не Python-пакет |
| `examples/` | Запускаемые примеры общего HTTP-клиента |
| `datasets/` | YAML-бенчмарки: `corpus_info.yaml`, `questions.yaml`, `docs/` |
| `notebooks/` | Ноутбуки подготовки BL-корпуса |
| `legacy/` | Исходные вопросы BL до чистки |
| `generated/` | Выводы прогонов (gitignored) в явно заданных каталогах |

Начало работы, HTTP-контракт и подключение своего сервера описаны в корневом
README. Инструкции по датасетам, оценке и отчётам находятся в
`natural_rag_evals/README.md`. Запуск и параметры движка описаны в
`engines/<engine>/README.md`, полные списки CLI-флагов доступны через
`--help`. Локальные процедуры находятся в `engines/<engine>/local/`.
`plan.md` служит планом миграции. Рабочие команды поддерживайте в README
и запускаемых примерах.

## Импорты и запуск

`engines/` не является Python-пакетом: не создавайте `engines/__init__.py`, не
используйте импорты `engines.<engine>...` и не добавляйте его в setuptools.
Запускайте файлы по пути, например `python engines/ragu/ragu_run.py`. Внутри
сценария соседние модули движка импортируются обычным именем (`from
ragu_pipelines import RAGUPipeline`), без относительных импортов.

Общие модули импортируются абсолютно:

```python
from rest_api_rag.client import EngineClient
from rest_api_rag.server import APIError, EngineServer
from natural_rag_evals.utils import atomic_write
```

CLI оценки использует `natural_rag` и `rest_api_rag`. Серверные адаптеры
наследуют `EngineServer` и реализуют `health()`, `build(request)` и
`answer(request)`. Общий код не импортирует конкретные движки.

## Канонические раннеры (правило «один движок — один скрипт»)

| Движок/задача | Скрипт | Примечание |
|---|---|---|
| RAGU | `engines/ragu/ragu_run.py` | query engines: local / query_plan / naive / decision / query_plan_decision; `--index-dir`, `--answers-dir`, `--always-answer`, `--reason-first`, `--limit-docs/questions`; decision engines: `--decision-model-name`, `--decision-*`, `--select-*` |
| LightRAG | `engines/lightrag/lightrag_run.py` | `--query-mode`, `--index-dir`, `--answers-dir` |
| FastGraphRAG | `engines/fast_graphrag/fast_graphrag_run.py` | Отдельное окружение |
| NanoGraphRAG | `engines/nano_graphrag/nano_graphrag_run.py` | |
| HippoRAG | `engines/hipporag/run_hippo.py` | Отдельное окружение |
| Baseline (без графа) | `engines/baseline/baseline_run.py` | Использует внешний `ragu.models.llm.LLM` |
| Wikontic | `engines/wikontic/wikontic_run.py` | Режимы dynamic/structured |
| Оценка ответов | `python -m natural_rag_evals evaluate` | LLM-судья проверяет рубрики или сравнивает ответ с эталоном |

Для новых экспериментов вместо CLI движков используйте
`engines/<engine>/serve.py` и `python -m natural_rag_evals`. Старые CLI
сохранены с явным назначением:

- LightRAG, FastGraphRAG, HippoRAG и NanoGraphRAG открывают индексы без
  HTTP-манифеста.
- RAGU и Wikontic используют CLI для старых индексов и повторной генерации
  ответов.
- Baseline открывает через CLI доверенные `entries.pkl`, которые HTTP-сервер
  не загружает.

Все раннеры конфигурируются argparse-флагами с env-fallback там, где он предусмотрен (DATASET_PATH,
OPENAI_BASE_URL, LLM_MODEL, EMBED_MODEL, EMBEDDING_DIM, …).
Указывайте датасет явно через `--dataset-path` или `DATASET_PATH`.
Не создавайте копий раннеров под конкретный датасет/модель —
параметризуйте существующие.

Для смоука любого бенчмарка: `--limit-docs N --limit-questions N`.

## Бенчмарки

Реестр — `natural_rag/benchmarks.py` (имя → путь, формат, язык, количества,
флаги). Таблицу выводит `python -m natural_rag.benchmarks`. Загрузка датасета:
`RAGDataset.load_from_dir(path)` — YAML-каталог с `corpus_info.yaml`,
`questions.yaml` и `docs/`.

## Установка

Python ≥3.12. Корневой `uv sync --locked` ставит HTTP-клиент, работу с
датасетами. Extras `judge`, `dashboard` и `notebooks` устанавливаются по задаче.

Держите окружения движков отдельно. У HTTP-серверов собственные lock-файлы,
инструкции для старых CLI лежат в README движков. При прямом запуске
`serve.py` в отдельном окружении добавьте корень репозитория в `PYTHONPATH`.
Для Docker передавайте `--build-context rest_api_rag=./rest_api_rag`.
У FastGraphRAG, HippoRAG и RAGU разные пины openai/tiktoken.

**Релиз и dev-сборка RAGU взаимоисключающие** — оба ставят пакет `ragu`.
Команды установки dev-ветки и decision-model форка — в
`engines/ragu/README.md`.

## Нормы работы

- **Перед длинным прогоном**: назвать цену в GPU-часах и риск; смоук на
  bl_tiny обязателен.
- **Preflight до платных ответов**: сначала проверить бандл/индекс и префиксы
  без API, затем подобрать безопасный hop depth, затем запускать генерацию.
  Порядок и команды — в `engines/wikontic/local/README.md`.
- **CRLF**: `.gitattributes` держит LF для `*.sh`.
- **Ответственный LLM-ответчик один на все движки** (gpt-4o-mini),
  судья — другой (gemini-3-flash-preview): так изолируется качество
  построения графа.
- **Проверки кода без счёта**: `python -m unittest discover -s tests/smoke`.

## Типичные ошибки

- **openai ≥3 ломает любой RAGU** (0.0.3 и dev): у RAGU в logger.py хак
  `openai._utils._logs.httpx_logger`, удалённый в openai 3. Пин
  `openai>=2.21.0,<3` для CLI задан в `engines/ragu/requirements-cli.txt`.
- **vLLM/transformers**: transformers ≥5 ломает конфиг GigaChat
  (пин `>=4.40,<5` в `engines/wikontic/requirements-cli.txt`);
  `VLLM_USE_FLASHINFER_SAMPLER=0` при CUDA 11.
- **Несовместимые окружения**: ошибки openai/tiktoken после установки второго
  движка обычно означают, что FastGraphRAG или HippoRAG поставлены в общее
  окружение. Пересоберите отдельные окружения по `pyproject.toml`.
- **Точка в имени модели → имя Qdrant-коллекции**: см. `sanitize_prefix`
  (`engines/wikontic/wikontic_prefix.py`).
- **Молчаливая потеря документов**: следить за `NO TRIPLETS STORED` и
  `empty_docs` (`engines/wikontic/graph_health.py`).
- **Пустые ответы по вывезенному Wikontic-индексу**: до API запустить
  `validate_index.py`, `measure_hop_depth.py` и `answer_from_index.py
  --preflight-only`; неверный префикс коллекции сам не падает.
