# План переноса движков в `engines/` и общего кода в `natural_rag_evals/`

## Желаемый результат

Сгруппировать код, раннеры, локальные утилиты и кластерные сценарии каждого
движка в собственном каталоге `engines/<engine>/`. Общий инфраструктурный код и
общие сценарии разместить в пакете `natural_rag_evals/` в корне репозитория.
`natural_rag_evals` — обычный Python-пакет, который зависит от `natural_rag`.

В `natural_rag/` должны остаться только независимые от движков модели данных,
загрузка датасетов, реестр бенчмарков, визуализация и способы оценки. В этом
каталоге не должно остаться имён RAGU, LightRAG, NanoGraphRAG, FastGraphRAG,
HippoRAG, Wikontic и Baseline ни в коде, ни в комментариях и docstring.

Миграция меняет расположение кода и команды запуска, но сохраняет поведение
движков, формат индексов и результатов. Старые Python import-path и команды
`python runs/...` после завершения миграции не поддерживаются; transitional
re-export-заглушки в `natural_rag` не нужны.

## Целевая структура

```text
natural_rag/
├── __init__.py
├── data.py
├── dataset.py
├── benchmarks.py
├── dashboard.py
└── evaluation/              # Только если из общих сценариев выделяются
    └── ...                  # переиспользуемые независимые функции оценки

natural_rag_evals/           # Python-пакет, зависящий от natural_rag
├── __init__.py
├── rag_pipeline.py          # Текущий базовый класс из pipelines/__init__.py
├── run_layout.py            # Текущий paths.py
├── engine_timing.py         # Текущий timing.py
├── endpoint_guard.py        # Текущий url_guard.py
├── index_stats.py
├── test_all.py
├── evaluation/
│   ├── __init__.py
│   ├── convert_answers.py
│   ├── jsonl_llm_judge_evaluate.py
│   ├── judge_answers.py
│   ├── build_graphrag_bench_input.py
│   └── ...
└── cluster/
    ├── __init__.py
    ├── eval_universal.sh
    ├── run_universal.sh
    ├── show_progress.sh
    └── time_phase.py

engines/
├── ragu/
│   ├── ragu_pipelines.py
│   ├── cosine_decision_model.py
│   ├── ragu_run.py
│   ├── context.py
│   ├── evaluate_bl.py
│   ├── check_index_ready.py
│   ├── local/
│   └── cluster/
├── baseline/
│   ├── baseline_run.py
│   ├── build.py
│   ├── routines.py
│   ├── tree.py
│   └── ...
├── lightrag/
│   ├── lightrag_pipelines.py
│   ├── lightrag_run.py
│   ├── check_index_ready.py
│   └── cluster/
├── nano_graphrag/
│   ├── nano_graphrag_pipelines.py
│   └── nano_graphrag_run.py
├── fast_graphrag/
│   ├── fast_graphrag_pipelines.py
│   └── fast_graphrag_run.py
├── hipporag/
│   ├── hipporag_pipelines.py
│   ├── run_hippo.py
│   └── cluster/
└── wikontic/
    ├── wikontic_pipeline.py
    ├── wikontic_prefix.py
    ├── graph_health.py
    ├── wikontic_run.py
    ├── answers.py
    ├── setup_ontology.py
    ├── local/
    └── cluster/
```

Фактические имена сценариев можно сохранять близкими к текущим, но импортируемые
модули должны иметь уникальные имена. Не создавать одноимённые `pipeline.py`,
`timing.py` или `paths.py` в разных каталогах: при файловом запуске это повышает
риск импорта не того модуля.

## Общие правила для всех шагов

### Как выполняется план

- Каждый шаг выполняет отдельный агент в новом контексте. Агент получает этот
  файл целиком и номер шага; все предыдущие шаги считаются выполненными.
- Выполнять только назначенный шаг. Не переносить файлы следующих шагов и не
  переделывать результаты предыдущих шагов без необходимости для текущего.
- Перед изменениями проверить фактическое состояние репозитория: оно является
  источником истины относительно уже выполненных шагов. Если обязательный
  результат предыдущего шага отсутствует, остановиться и сообщить о конкретном
  несоответствии, а не выполнять чужой шаг.
- После шага код и автоматически вызываемые пути должны быть согласованы:
  нельзя оставлять сценарии, ссылающиеся на уже удалённые файлы. Документацию
  полностью обновляет отдельный шаг, но найденные в текущем шаге команды в
  переносимых файлах нужно исправлять сразу.
- Все команды запускаются из корня репозитория. Выполнять только быстрые проверки
  из назначенного шага: разбор Python без запуска модулей, `bash -n`, dry-run,
  текстовый поиск и чистые функции раскладки путей. Они не должны требовать GPU,
  внешних сервисов или загрузки больших данных.
- Не запускать движки, индексацию, генерацию ответов, LLM-оценку, preflight с
  сетевыми подключениями, кластерные задания или прогоны на `bl_tiny`. Не
  устанавливать зависимости и extras и не создавать отдельные окружения ради
  проверок. Невыполненные по этой причине проверки не нужны; в итоговом отчёте
  достаточно перечислить фактически выполненные быстрые проверки.
- Не менять поведение за пределами назначенного переноса и не исправлять
  попутно обнаруженные unrelated bugs. Сообщить о них в итоговом отчёте.

### Импорты и запуск

`engines/` — только организационная директория, а не Python-пакет:

- не создавать `engines/__init__.py`;
- не использовать импорты `engines.ragu...` и т. п.;
- не добавлять `engines*` в setuptools;
- не рассчитывать на запуск через `python -m engines...`;
- код движков запускается из исходного чекаута, а не импортируется из wheel
  `natural_rag`.

Канонические команды имеют вид:

```bash
python engines/ragu/ragu_run.py ...
python engines/lightrag/lightrag_run.py ...
python engines/wikontic/wikontic_run.py ...
```

Python автоматически добавляет каталог сценария в `sys.path`, поэтому модули того
же движка импортируются как соседние файлы:

```python
from ragu_pipelines import RAGUPipeline
```

Относительные импорты `from .module import ...` в сценариях движков не
использовать. Если внешний сценарий импортирует исполняемый раннер или адаптер,
его нужно перенести к этому движку в том же шаге либо вынести повторно
используемую функцию в подходящий общий модуль. Не добавлять `runs/`, `engines/`
или каталог движка в `sys.path` ради сохранения старого расположения.

Импорты общих модулей должны быть абсолютными:

```python
from natural_rag_evals.rag_pipeline import RAGPipeline
from natural_rag_evals.run_layout import resolve_run_dirs
from natural_rag_evals.engine_timing import IndexTimer
from natural_rag_evals.endpoint_guard import assert_http_url
```

`natural_rag` и `natural_rag_evals` доступны через существующую установку
`pip install -e .` или через корень репозитория в `sys.path`. Для общих модулей не
создавать файловый пролог, изменяющий `sys.path`. Корневой
`natural_rag_evals/__init__.py` не должен автоматически импортировать оценочные
сценарии и их необязательные зависимости.

Направление зависимостей:

```text
natural_rag  ←  natural_rag_evals  ←  адаптеры и сценарии движков
```

- `natural_rag` не импортирует ничего из `natural_rag_evals` и `engines`.
- `natural_rag_evals` может импортировать `Document`, `RAGDataset` и модели
  оценки из `natural_rag`, но не конкретные движки.
- Адаптер одного движка не импортирует адаптер другого.
- Baseline продолжает использовать внешний пакет `ragu.models.llm.LLM`; это
  зависимость Baseline на внешнюю библиотеку, а не на код `engines/ragu`.

### Неизменяемое поведение и данные

- Сохранить все argparse-флаги, env-fallback и правило «один движок — один
  канонический раннер». Не создавать новых копий под датасеты или модели.
- Сохранить `resolve_run_dirs`, `sanitize_model_name` и
  `dataset_name_from_path` с прежним поведением.
- Сохранить раскладку `generated/<run>/<dataset>/[<index-model>]/index|answers`,
  значения поля `engine`, `RUN_ID` и имена выходных каталогов.
- Сохранить схемы `index_timing.jsonl` и `index_summary.json`.
- Сохранить алгоритм `sanitize_prefix`, физические имена Qdrant-коллекций,
  Wikontic-манифесты и структуру экспортированных бандлов.
- Сохранить нумерацию ответов по позиции вопроса и формат `<i>.context.json`.
- Не менять логику vLLM, Qdrant, SLURM, таймауты, пресеты моделей, правила resume
  или выбор датасетов.
- Не менять одновременно с переносом LLM/embedding-библиотеки, базовые
  зависимости, существующие extras, пины и `tool.uv.conflicts`. Не объединять
  несовместимые окружения движков.
- Сгенерированные метаданные пакета обновлять только штатной командой сборки или
  установки; `natural_rag.egg-info/SOURCES.txt` вручную не редактировать.

## Последовательность шагов

### Шаг 1 — Создать `natural_rag_evals` и перенести общую инфраструктуру

**Результат:** существует устанавливаемый пакет `natural_rag_evals` с базовым
интерфейсом, раскладкой путей, таймингом и URL guard; текущие адаптеры и сценарии
используют его через абсолютные импорты.

**Действия:**

1. До переноса зафиксировать в выводе локальной Python-команды результаты
   `resolve_run_dirs`, `sanitize_model_name` и `dataset_name_from_path` для
   обычного пути, `index_model` со слэшем и имени модели с точкой.
2. Создать `natural_rag_evals/__init__.py` без тяжёлых автоматических импортов.
3. Перенести базовый `RAGPipeline` из `natural_rag/pipelines/__init__.py` в
   `natural_rag_evals/rag_pipeline.py`. Убрать автоматический импорт базового
   класса и движков через старый модуль у всех текущих потребителей.
4. Перенести `natural_rag/paths.py`, `timing.py` и `url_guard.py` в
   `run_layout.py`, `engine_timing.py` и `endpoint_guard.py`; обновить все
   рабочие импорты в репозитории.
5. Настроить `[tool.setuptools.packages.find]` на включение `natural_rag*` и
   `natural_rag_evals*` и исключение `engines*`. Задекларировать package-data для
   будущих `natural_rag_evals/cluster/*.sh`; сами shell-файлы появятся позже.
6. Сверить результаты функций раскладки путей с зафиксированными до переноса.

**Проверки:**

- `python scripts/validate_repo.py --skip-loaders`.
- Быстрый импорт `natural_rag.dataset`, `natural_rag.data`,
  `natural_rag.benchmarks`, `natural_rag.dashboard` и четырёх новых общих модулей
  в текущем окружении без установки зависимостей и импорта движков.
- Поиском подтвердить отсутствие рабочих импортов `natural_rag.paths`,
  `natural_rag.timing`, `natural_rag.url_guard` и базового класса из
  `natural_rag.pipelines`.

### Шаг 2 — Перенести ядро и канонический раннер RAGU

**Результат:** адаптер, decision model и раннер RAGU находятся в `engines/ragu/`;
скрытая зависимость от `write_context` устранена.

**Действия:**

1. Перенести `ragu_pipelines.py` и `cosine_decision_model.py` из
   `natural_rag/pipelines/` в `engines/ragu/` и обновить их импорты на соседние
   модули и `natural_rag_evals`.
2. До удаления старого раннера вынести `write_context` из `runs/ragu_run.py` в
   `engines/ragu/context.py`; импорт модуля не должен запускать argparse.
3. Перенести `runs/ragu_run.py` в `engines/ragu/ragu_run.py`, сохранив CLI.
4. В этом же шаге перенести `runs_local/replay_decisions.py` в
   `engines/ragu/local/replay_decisions.py` и подключить `write_context` как
   соседний модуль. Если обнаружатся другие импорты `ragu_run.py`, перенести их
   потребителей к RAGU или вынести используемые функции по тем же правилам.
5. Обновить рабочие ссылки на новый раннер в `runs/test_all.py`, shell-файлах и
   других автоматически вызываемых сценариях. Остальные локальные утилиты RAGU
   пока не переносить.

**Проверки:**

- Разбор перенесённых Python-файлов через `ast.parse` без их импорта и запуска.
- Команда RAGU в `runs/test_all.py --dry-run` указывает на существующий файл.
- Поиском подтвердить, что `write_context` импортируется из нового модуля, а старый
  путь к `replay_decisions.py` не используется в рабочих сценариях.

### Шаг 3 — Перенести Baseline

**Результат:** весь Baseline и его канонический раннер находятся в
`engines/baseline/`; `natural_rag/baseline/` удалён.

**Действия:**

1. Перенести содержимое `natural_rag/baseline/` в `engines/baseline/` и заменить
   внутренние `natural_rag.baseline...` на соседние импорты.
2. Перенести `runs/baseline_run.py` в `engines/baseline/baseline_run.py`.
3. Сохранить зависимость от внешнего `ragu.models.llm.LLM`, не подключая код из
   `engines/ragu`.
4. Обновить рабочие ссылки на адаптер и раннер, включая `runs/test_all.py` и
   вызывающие его shell-сценарии.

**Проверки:**

- Разбор перенесённых Python-файлов через `ast.parse` без их импорта и запуска.
- Отсутствие `natural_rag/baseline/` и рабочих импортов `natural_rag.baseline`.
- Команда Baseline в `runs/test_all.py --dry-run` указывает на существующий файл.

### Шаг 4 — Перенести LightRAG

**Результат:** адаптер и канонический раннер LightRAG находятся в
`engines/lightrag/`.

**Действия:**

1. Перенести `natural_rag/pipelines/lightrag_pipelines.py` в
   `engines/lightrag/lightrag_pipelines.py`.
2. Перенести `runs/lightrag_run.py` в `engines/lightrag/lightrag_run.py`.
3. Обновить соседние и общие импорты, все автоматические вызовы раннера и его
   команду в `runs/test_all.py`.
4. Смешанный `runs/check_index_ready.py` в этом шаге не разделять, если он ещё
   используется обоими движками; его обработка входит в шаг 9.

**Проверки:** разбор перенесённых Python-файлов через `ast.parse` без импорта и
dry-run команды с существующим путём к раннеру.

### Шаг 5 — Перенести NanoGraphRAG

**Результат:** адаптер и канонический раннер NanoGraphRAG находятся в
`engines/nano_graphrag/`.

**Действия:** перенести `nano_graphrag_pipelines.py` и
`runs/nano_graphrag_run.py`, обновить соседние/общие импорты, все автоматические
вызовы и `runs/test_all.py`. Не менять параметры и зависимости движка.

**Проверки:** разбор перенесённых Python-файлов через `ast.parse` без импорта и
dry-run команды с существующим путём к раннеру.

### Шаг 6 — Перенести FastGraphRAG

**Результат:** адаптер и канонический раннер FastGraphRAG находятся в
`engines/fast_graphrag/`.

**Действия:** перенести `fast_graphrag_pipelines.py` и
`runs/fast_graphrag_run.py`, обновить соседние/общие импорты, все автоматические
вызовы и `runs/test_all.py`. Не менять отдельное окружение и пины движка.

**Проверки:** разбор перенесённых Python-файлов через `ast.parse` без импорта и
dry-run команды с существующим путём к раннеру.

### Шаг 7 — Перенести HippoRAG

**Результат:** адаптер и канонический раннер HippoRAG находятся в
`engines/hipporag/`.

**Действия:** перенести `hipporag_pipelines.py` и `runs/run_hippo.py`, обновить
соседние/общие импорты, все автоматические вызовы и `runs/test_all.py`. Не менять
отдельное окружение и пины движка.

**Проверки:** разбор перенесённых Python-файлов через `ast.parse` без импорта и
dry-run команды с существующим путём к раннеру.

### Шаг 8 — Перенести ядро и канонический раннер Wikontic

**Результат:** адаптер, prefix/health-утилиты, раннер и ответы по готовому индексу
находятся в `engines/wikontic/`; скрытая зависимость от `run_answers` устранена.

**Действия:**

1. Перенести `natural_rag/pipelines/wikontic_pipeline.py`,
   `natural_rag/wikontic_prefix.py` и `natural_rag/graph_health.py` в
   `engines/wikontic/` и обновить импорты.
2. Вынести `run_answers` из `runs/wikontic_run.py` в
   `engines/wikontic/answers.py`; импорт модуля не должен запускать argparse.
3. Перенести `runs/wikontic_run.py` в `engines/wikontic/wikontic_run.py`.
4. В этом же шаге перенести `runs_local/answer_from_index.py` в
   `engines/wikontic/local/answer_from_index.py` и подключить `run_answers` как
   соседний модуль. Так же обработать любые другие обнаруженные импорты раннера.
5. Перенести `scripts/setup_wikontic_ontology.py` в
   `engines/wikontic/setup_ontology.py`, если он ещё находится в `scripts/`.
6. Обновить автоматические вызовы раннера и `answer_from_index.py`, включая
   `runs/test_all.py` и shell-сценарии. Сохранить прежние prefix, манифесты,
   Qdrant-коллекции и формат бандлов.

**Проверки:**

- Разбор перенесённых Python-файлов через `ast.parse` без их импорта и запуска.
- Команда Wikontic в `runs/test_all.py --dry-run` указывает на существующий файл.
- Отсутствие рабочих импортов `natural_rag.wikontic_prefix` и
  `natural_rag.graph_health`.
- Текстовый поиск подтверждает, что `run_answers` импортируется из нового модуля,
  а алгоритм `sanitize_prefix` и строки префиксов коллекций не изменены.

### Шаг 9 — Разнести общие и смешанные сценарии из `runs/`

**Результат:** все канонические раннеры уже перенесены; оставшиеся сценарии
`runs/` распределены между общей оценкой и конкретными движками.

**Действия:**

1. Перенести `convert_answers.py`, `jsonl_llm_judge_evaluate.py`,
   `judge_answers.py`, `build_graphrag_bench_input.py` и связанный
   `prepare_graphrag_bench.py` в `natural_rag_evals/evaluation/`. Разместить там
   общие EM/F1 и преобразования ответов; не импортировать движки.
2. Перенести `runs/index_stats.py` в `natural_rag_evals/index_stats.py`.
3. Разделить `runs/check_index_ready.py` на
   `engines/ragu/check_index_ready.py` и
   `engines/lightrag/check_index_ready.py`. Общую раскладку каталогов брать из
   `natural_rag_evals.run_layout`, а обязательные файлы и probe хранить рядом с
   движком.
4. Перенести `runs/ragu_evaluate.py` в `engines/ragu/evaluate_bl.py`, не меняя
   LLM-клиент.
5. Перенести `runs/ragu_dash.py` к RAGU либо предварительно параметризовать путь
   к результатам и вынести в общие сценарии. Жёстко зашитого RAGU-пути в общей
   утилите быть не должно.
6. Перенести `runs/test_all.py` в `natural_rag_evals/test_all.py` и заменить
   формирование `runs/{script}` на явные пути ко всем новым раннерам.
7. Обновить оставшиеся рабочие вызовы перенесённых утилит. `runs/README.md`
   пока сохранить как источник для шага документации.

**Проверки:**

- `python natural_rag_evals/test_all.py --dry-run`: каждая команда указывает на
  существующий файл и использует правильный движок.
- Разбор всех перенесённых Python-файлов через `ast.parse` без их импорта и
  запуска.
- Текстовый поиск подтверждает, что списки обязательных файлов и probe остались в
  версиях `check_index_ready.py` соответствующих движков, а общие оценки не
  импортируют движки. Запускать probe и оценки не требуется.

### Шаг 10 — Перенести оставшиеся локальные утилиты RAGU

**Результат:** RAGU-специфичные файлы из `runs_local/` находятся в
`engines/ragu/local/` и не импортируют исполняемые раннеры.

**Действия:**

1. По фактическим импортам и форматам данных отнести к RAGU decision model,
   RAGU-граф, `oracle_reader.py`, `graph_reachability.py`,
   `ppr_reachability.py`, `retrieval_funnel.py`, сервер и проверку
   RAGU-эмбеддера, варианты MuSiQue, сбор/переоценку решений и калибровку
   decision model. Это включает оставшиеся применимые файлы
   `harvest_decisions.py`, `rescore_decisions.py`, `train_brier_readout.py`,
   `refill_contexts.py`, `serve_embedder.py`, `check_embedder.py`,
   `gold_recall.py`, `calibration_report.py` и `run_musique_variant.sh`.
2. Перенести их в `engines/ragu/local/`; повторно используемые функции из
   раннеров подключать через обычные модули RAGU.
3. Обновить все автоматические вызовы и пути к данным, не меняя алгоритмы,
   параметры и форматы результатов.
4. Если файл по фактическим зависимостям оказался общим или относится к другому
   движку, оставить его соответствующему шагу и перечислить в отчёте.

**Проверки:** разбор Python через `ast.parse`, `bash -n` для shell-файлов и
отсутствие рабочих ссылок на старые пути перенесённых файлов. Локальные команды
на сохранённых данных не запускать.

### Шаг 11 — Перенести оставшиеся локальные утилиты Wikontic

**Результат:** Wikontic-специфичные файлы из `runs_local/` находятся в
`engines/wikontic/local/`.

**Действия:**

1. Перенести `validate_index.py`, `backfill_entity_aliases.py`,
   `measure_hop_depth.py` и другие утилиты Wikontic-бандлов и Qdrant.
2. Обновить соседние импорты и вызовы, сохранив манифесты, физические имена
   коллекций и структуру экспортированных бандлов.
3. Если утилита содержит и общий отчёт, и интерпретацию Wikontic-отказов,
   Wikontic-ветку оставить здесь, а общий код подготовить без импорта движка.

**Проверки:** разбор Python через `ast.parse` без импорта и запуска, отсутствие
рабочих ссылок на старые пути. Валидацию существующего индекса не запускать.

### Шаг 12 — Разобрать общие локальные сценарии

**Результат:** оставшиеся файлы `runs_local/`, кроме README, классифицированы по
фактическим зависимостям; общие сравнения и оценки находятся в
`natural_rag_evals/`.

**Действия:**

1. Классифицировать `compare_runs.py`, `report_results.py`, `judge_yandex.py`,
   `eval_graphrag_bench.sh` и все ещё оставшиеся файлы по импортам и форматам
   данных, а не только по имени.
2. Действительно общие сравнения и оценку перенести в подходящие модули
   `natural_rag_evals/`; движковые ветки и файлы перенести к соответствующему
   движку, не добавляя обратных импортов в общий код.
3. Если общий отчёт содержит отдельную ветку интерпретации Wikontic-отказов,
   использовать вынесенную Wikontic-утилиту как отдельный сценарий; общий код не
   должен её импортировать.
4. Обновить автоматические вызовы. `runs_local/README.md` сохранить до шага 17;
  `__pycache__` не переносить.

**Проверки:** разбор Python через `ast.parse`, `bash -n` для shell-файлов и
отсутствие движковых импортов в `natural_rag_evals`. Сравнения на сохранённых
данных не запускать.

### Шаг 13 — Перенести кластерные сценарии RAGU

**Результат:** RAGU-пресеты и decision/oracle-задания находятся в
`engines/ragu/cluster/`.

**Действия:**

1. Перенести `graphbench_ragu.sh`, `run_universal_ragu.sh`,
   `oracle_reader.sbatch`, `judge_oracle.sh`, `judge_variants.sh` и другие файлы,
   которые по фактическому содержимому относятся только к RAGU.
2. Заменить вызовы `runs/...`, `runs_local/...` и `runs_cluster/...` на пути от
   `${project_root}` к текущим расположениям.
3. Обновить цели, найденные через `BASH_SOURCE` или `dirname $0`.
4. Сохранить SLURM-параметры, пресеты, таймауты, resume и выбор датасетов.

**Проверки:** `bash -n` для каждого перенесённого `.sh`, проверка существования
всех локальных целей вызовов и отсутствие старых рабочих путей. Кластерный запуск
не выполнять.

### Шаг 14 — Перенести кластерные сценарии Wikontic

**Результат:** Wikontic-пресеты и сценарии находятся в
`engines/wikontic/cluster/` и разрешают вспомогательные файлы от нового каталога.

**Действия:**

1. Перенести `run_universal_wikontic.sh`, `launch_wikontic_*.sh`, оба сценария
   MuSiQue, `build_ontology.sh`, `smoke_index.sh`, `export_index.sh` и
   `retry_documents.py`.
2. Заменить старые вызовы на пути от `${project_root}`; обновить цели через
   `BASH_SOURCE`/`dirname $0`. В частности, `smoke_index.sh` должен находить
   Wikontic-пресеты в новом каталоге.
3. Обновить связанные вызовы `answer_from_index.py`, setup ontology и других уже
   перенесённых утилит. Не менять vLLM, Qdrant, SLURM, таймауты и пресеты моделей.

**Проверки:** `bash -n`, синтаксис Python, существование локальных целей и
отсутствие старых рабочих путей. Кластерный и платный smoke не выполнять.

### Шаг 15 — Перенести оставшиеся и общие кластерные сценарии

**Результат:** сценарии LightRAG и HippoRAG находятся у своих движков, а общие
оркестраторы — в `natural_rag_evals/cluster/` и включаются в package-data.

**Действия:**

1. Перенести `graphbench_lightrag.sh` в `engines/lightrag/cluster/`, а
   `graphbench_hipporag.sh` — в `engines/hipporag/cluster/`.
2. Перенести общие `eval_universal.sh`, `show_progress.sh`, `time_phase.py` и
   универсальный оркестратор `run_universal.sh` для LightRAG/FastGraphRAG в
   `natural_rag_evals/cluster/`.
3. Обновить пути от `${project_root}`, относительные цели и вызовы общей оценки.
   Проверить, что в общем оркестраторе нет неявной зависимости от других движков.
4. Проверить package-data: shell-сценарии `natural_rag_evals/cluster/` должны
   попадать в wheel. `runs_cluster/README.md` сохранить до шага 17.

**Проверки:** `bash -n` для всех `.sh` внутри `engines` и
`natural_rag_evals/cluster`, синтаксис Python, существование целей вызовов и
отсутствие рабочих ссылок на `runs_cluster/...`.

### Шаг 16 — Очистить ядро и обновить статическую валидацию

**Результат:** `natural_rag/` независим от движков, старые Python-пути удалены,
а `validate_repo.py` рекурсивно проверяет новую структуру.

**Действия:**

1. Удалить оставшиеся пустые `natural_rag/pipelines/` и другие уже перенесённые
   Python-каталоги. В `natural_rag/` оставить только `data.py`, `dataset.py`,
   `dashboard.py`, `benchmarks.py` и при необходимости независимую `evaluation/`.
2. Очистить `benchmarks.py` от движковых примечаний:
   - рекомендации по времени индексации Wikontic перенести в документацию
     `engines/wikontic/`;
   - ссылку на `ragu_evaluate.py` заменить нейтральным названием
     чек-лист-оценки;
   - исторические упоминания `datasets/ragu_benchmarks` переформулировать без
     имени движка, сохранив смысл ручной установки датасета.
3. Обновить `scripts/validate_repo.py`: рекурсивный `rglob("*.py")` для
   `natural_rag`, `natural_rag_evals`, `engines` и `scripts`; `bash -n` для всех
   `.sh` внутри `engines` и `natural_rag_evals/cluster`.
4. Обновить docstring и комментарии перенесённых файлов, которые описывают старые
   модули или команды.
5. Не удалять каталоги `runs/`, `runs_local/`, `runs_cluster/`, если в них ещё
   остаются README для следующего шага.

**Проверки:**

- `python scripts/validate_repo.py --skip-loaders`.
- Поиск по `natural_rag/` подтверждает отсутствие имён всех движков, включая
  комментарии и docstring.
- Поиск по рабочему коду подтверждает отсутствие `natural_rag.pipelines`,
  `natural_rag.baseline`, `natural_rag.paths`, `natural_rag.timing`,
  `natural_rag.graph_health`, `natural_rag.wikontic_prefix` и вызовов старых
  `runs/*.py`.

### Шаг 17 — Обновить документацию и удалить старые каталоги сценариев

**Результат:** актуальные инструкции описывают только новую структуру; старые
`runs/`, `runs_local/` и `runs_cluster/` удалены после переноса их README.

**Действия:**

1. Обновить корневые `README.md` и `AGENTS.md`: карту репозитория, таблицу
   канонических раннеров, команды проверки и типичные ошибки.
2. Разнести инструкции из `runs/README.md`, `runs_local/README.md` и
   `runs_cluster/README.md` между соответствующими каталогами движков и
   `natural_rag_evals/`. Сохранить предупреждения об отдельных окружениях,
   стоимости GPU и порядке preflight.
3. Обновить все рабочие команды и ссылки в `README.md`, `docs/benchmarks.md` и
   актуальных инструкциях, включая примеры импортов.
4. Не переписывать массово исторические записи `docs/research_journal.md`.
   Добавить в начало краткую заметку о новой структуре и о том, что старые пути
   в исторических записях относятся к прежней раскладке.
5. После переноса полезного содержимого README удалить ставшие ненужными
   `runs/`, `runs_local/` и `runs_cluster/`, включая старые сгенерированные
   `__pycache__`, но не затрагивать артефакты в `generated/`.

**Проверки:** поиск по актуальной документации не находит старых команд и ссылок;
команды README указывают на существующие файлы;
`python scripts/validate_repo.py --skip-loaders` проходит.

### Шаг 18 — Выполнить финальную проверку миграции

**Результат:** быстрыми проверками подтверждены структура, упаковка и пути запуска;
движки и внешние сервисы не запускаются.

**Действия и проверки:**

1. Запустить `python scripts/validate_repo.py --skip-loaders` и
   `python natural_rag_evals/test_all.py --dry-run`; проверить каждый путь и
   движок в напечатанных командах.
2. Повторить поиск имён движков в `natural_rag/` и старых import-path/команд во
   всём актуальном коде и документации, исключая исторический журнал.
3. Если штатный сборщик уже доступен, собрать wheel без изоляции, установки и
   скачивания зависимостей, затем проверить его содержимое как архив: оба
   Python-пакета и shell-сценарии `natural_rag_evals/cluster/` присутствуют,
   `engines/` отсутствует. Если это требует установки сборщика или зависимостей,
   ограничиться статической проверкой `pyproject.toml` и указать это в отчёте.
4. В текущем окружении без установки пакета и extras выполнить быстрый импорт
   `natural_rag.dataset`, `natural_rag.data`, `natural_rag.benchmarks`,
   `natural_rag.dashboard`, `natural_rag_evals.rag_pipeline`,
   `natural_rag_evals.run_layout`, `natural_rag_evals.engine_timing` и
   `natural_rag_evals.endpoint_guard`. При отсутствии уже установленной базовой
   зависимости не устанавливать её, а зафиксировать ограничение в отчёте.
5. Чистыми Python-вызовами без загрузки датасетов проверить совместимость
   `resolve_run_dirs`, `sanitize_model_name` и `dataset_name_from_path` на обычном
   пути, `index_model` со слэшем и имени модели с точкой.
6. Для всех кластерных сценариев выполнить только `bash -n` и статическую проверку
   целей. Существующие индексы не открывать, адаптеры и раннеры не импортировать
   и не запускать.
7. В итоговом отчёте перечислить выполненные быстрые проверки и найденные
   отклонения. Не объявлять миграцию проверенной, если одна из этих доступных
   проверок завершилась ошибкой.
