# AGENTS.md — инструкция для агентов, работающих с natural_rag

Рабочий язык проекта — русский. Это исследовательский фреймворк для
сравнения GraphRAG-движков (RAGU, LightRAG, NanoGraphRAG, FastGraphRAG,
HippoRAG, Wikontic + безграфовый baseline) на QA-бенчмарках.

Все команды запускаются из корня репозитория.

## Карта репозитория

| Путь | Назначение |
|---|---|
| `natural_rag/` | Независимый от движков пакет: модели данных (`data.py`), загрузка YAML-датасетов (`dataset.py`), реестр бенчмарков (`benchmarks.py`), дашборд |
| `natural_rag_evals/` | HTTP-клиент (`engine_api.py`), пути вывода (`run_layout.py`), тайминг (`engine_timing.py`), URL guard (`endpoint_guard.py`), оценка (`evaluation/`), отчёты |
| `cascade/` | Общие Slurm-сценарии и пресеты в `cascade/<engine>/` |
| `engines/` | Адаптеры, канонические раннеры, локальные утилиты конкретных движков; организационный каталог, не Python-пакет |
| `examples/` | Запускаемые примеры общего HTTP-клиента |
| `scripts/` | Самопроверка репозитория (`validate_repo.py`) |
| `datasets/` | YAML-бенчмарки: `corpus_info.yaml`, `questions.yaml`, `docs/` |
| `notebooks/` | Ноутбуки подготовки BL-корпуса |
| `legacy/` | Исходные вопросы BL до чистки |
| `generated/` | Выводы прогонов (gitignored): `generated/<run>/<dataset>/[<index-model>/]{index,answers}` |

Начало работы, HTTP-контракт и подключение своего сервера описаны в корневом
README. Инструкции по датасетам, оценке и отчётам находятся в
`natural_rag_evals/README.md`. Запуск и параметры движка описаны в
`engines/<engine>/README.md`, полные списки CLI-флагов доступны через
`--help`. Инструкции Slurm и восстановления находятся в
`cascade/README.md`, локальные процедуры — в `engines/<engine>/local/`.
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
from natural_rag_evals.engine_api import EngineClient
from natural_rag_evals.run_layout import resolve_run_dirs
from natural_rag_evals.engine_timing import IndexTimer
from natural_rag_evals.endpoint_guard import assert_http_url
```

Направление зависимостей: `natural_rag` ← `natural_rag_evals` ← адаптеры и
сценарии движков. Общий код не импортирует конкретные движки.

## Канонические раннеры (правило «один движок — один скрипт»)

| Движок/задача | Скрипт | Примечание |
|---|---|---|
| RAGU | `engines/ragu/ragu_run.py` | query engines: local / query_plan / naive / decision / query_plan_decision; `--index-model`, `--short-answers`, `--always-answer`, `--reason-first`, `--limit-docs/questions`; decision engines: `--decision-model-name`, `--decision-*`, `--select-*` |
| LightRAG | `engines/lightrag/lightrag_run.py` | `--query-mode`, `--index-model`, `--short-answers` |
| FastGraphRAG | `engines/fast_graphrag/fast_graphrag_run.py` | Отдельное окружение |
| NanoGraphRAG | `engines/nano_graphrag/nano_graphrag_run.py` | |
| HippoRAG | `engines/hipporag/run_hippo.py` | Отдельное окружение |
| Baseline (без графа) | `engines/baseline/baseline_run.py` | Использует внешний `ragu.models.llm.LLM` |
| Wikontic | `engines/wikontic/wikontic_run.py` | Режимы dynamic/structured, scope corpus/per_sample |
| .txt → JSON ответов | `natural_rag_evals/evaluation/convert_answers.py` | |
| LLM-судья | `natural_rag_evals/evaluation/jsonl_llm_judge_evaluate.py` | Чистый OpenAI-клиент, не зависит от движка |
| Чек-лист-оценка BL | `engines/ragu/evaluate_bl.py` | |
| Судья + EM/F1 по индексу | `natural_rag_evals/evaluation/judge_answers.py` | Вызывается из `cascade/eval_universal.sh` |

Для новых экспериментов вместо CLI движков используйте
`engines/<engine>/serve.py` и `python -m natural_rag_evals`. Старые CLI
сохранены с явным назначением:

- LightRAG, FastGraphRAG, HippoRAG и NanoGraphRAG открывают индексы без
  HTTP-манифеста; CLI LightRAG и FastGraphRAG также вызывают их пресеты
  `cascade/<engine>/run_cli.sh` с отдельной оценкой судьёй.
- RAGU и Wikontic используют CLI в действующих пресетах Каскада, для старых
  индексов и связанных replay/export-процедур.
- Baseline открывает через CLI доверенные `entries.pkl`, которые HTTP-сервер
  не загружает.

Все раннеры конфигурируются argparse-флагами с env-fallback (DATASET_PATH,
OUTPUT_DIR, OPENAI_BASE_URL, LLM_MODEL, EMBED_MODEL, EMBEDDING_DIM, …).
Кластерные обёртки только поднимают vLLM/Qdrant и вызывают канонические
раннеры с env. Не создавайте копий раннеров под конкретный датасет/модель —
параметризуйте существующие.

Для смоука любого бенчмарка: `--limit-docs N --limit-questions N`.

## Бенчмарки

Реестр — `natural_rag/benchmarks.py` (имя → путь, формат, язык, количества,
флаги). Таблицу выводит `python -m natural_rag.benchmarks`. Загрузка датасета:
`RAGDataset.load_from_dir(path)` — YAML-каталог с `corpus_info.yaml`,
`questions.yaml` и `docs/`.

## Установка

Python ≥3.12. Корневой `uv sync --locked` ставит HTTP-клиент, работу с
датасетами и офлайн-оценку. Extras `judge`, `dashboard`, `notebooks` и
`benchmarks` устанавливаются по задаче.

Держите окружения движков отдельно. У HTTP-серверов собственные lock-файлы,
инструкции для старых CLI лежат в README движков. У FastGraphRAG, HippoRAG и
RAGU разные пины openai/tiktoken.

**Релиз и dev-сборка RAGU взаимоисключающие** — оба ставят пакет `ragu`.
Команды установки dev-ветки и decision-model форка — в
`engines/ragu/README.md`.

## Нормы работы

- **Кластер**: только через sbatch; партиции a100/a800; Docker запрещён;
  на вычислительных узлах нет интернета (модели/кэши локальные); сетевая ФС
  медленная (`--qdrant-timeout 120`).
- **Рабочая копия на кластере** `/userspace/sse/natural_rag` — не трогать и
  ничего в ней не удалять: там живые прогоны и индексы. Проверки — в
  отдельной новой папке.
- **Перед длинным прогоном**: назвать цену в GPU-часах и риск; смоук на
  bl_tiny (~20 мин, 1 GPU) обязателен. Для Wikontic —
  `cascade/wikontic/smoke_index.sh`.
- **Preflight до платных ответов**: сначала проверить бандл/индекс и префиксы
  без API, затем подобрать безопасный hop depth, затем запускать генерацию.
  Порядок и команды — в `engines/wikontic/local/README.md`.
- **CRLF**: `.gitattributes` держит LF для `*.sh` — не отменять; sbatch
  отвергает DOS line breaks.
- **Ответственный LLM-ответчик один на все движки** (gpt-4o-mini),
  судья — другой (gemini-3-flash-preview): так изолируется качество
  построения графа. Короткие ответы (`--short-answers`) для бенчмарков с
  короткими эталонами, но не для GraphRAG-Bench.
- **Проверки кода без счёта**: `python scripts/validate_repo.py --skip-loaders`
  проверяет синтаксис Python и shell, локальные ссылки в README и
  буквальные пути к исходникам в Bash-блоках README и shell-примерах;
  `python -m unittest discover -s tests/smoke` проверяет общий HTTP-клиент,
  тестовый сервер и статические правила Каскада. Полный
  `python scripts/validate_repo.py` дополнительно загружает доступные бенчмарки.

## Типичные ошибки

- **openai ≥3 ломает любой RAGU** (0.0.3 и dev): у RAGU в logger.py хак
  `openai._utils._logs.httpx_logger`, удалённый в openai 3. Пин
  `openai>=2.21.0,<3` для CLI задан в `engines/ragu/requirements-cli.txt`.
- **vLLM/transformers**: transformers ≥5 ломает конфиг GigaChat
  (пин `>=4.40,<5` в `engines/wikontic/requirements-cli.txt`);
  `VLLM_USE_FLASHINFER_SAMPLER=0` при CUDA 11. На кластере ставьте vLLM
  перед зависимостями CLI.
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
- **Случайный export до sbatch** может подменить датасет. Пресеты
  `cascade/wikontic/launch_wikontic_*.sh` зашивают конфиг и
  запускаются голым `sbatch`.
