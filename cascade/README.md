# Каскад

Из корня **отдельной рабочей копии** подавайте задания через `sbatch`
в партиции a100/a800. Не меняйте `/userspace/sse/natural_rag` с живыми
индексами. Docker запрещён. На вычислительных узлах нет интернета.
До длинного прогона оцените GPU-часы и риск и проверьте `bl_tiny`
(ориентир — 20 минут на одной GPU).

## Настройка кластера

В каждой сессии из корня своей копии выполните следующие команды.
Slurm открывает логи до начала задания. У старых сценариев абсолютные пути
в `#SBATCH`, поэтому переопределяйте и корень проекта, и оба файла логов.

```bash
export PROJECT_ROOT="$PWD"
mkdir -p logs
logs=(--output=logs/%x-%j.log --error=logs/%x-%j.err)
sinfo -o "%P %l %N %G %c %m"
df -hT /userspace/sse
ls /userspace/kms/models/ /userspace/kms/models/LLMs/
```

Держите модели, окружения и кэши на общей ФС с разрешённым исполнением.
Два окружения с torch/vLLM занимают около 25–30 ГБ, планируйте от 40 ГБ
с индексами. На login-узле настройте `/userspace/sse/env.sh` для своей учётной
записи (пример содержимого ниже), затем выполните `source /userspace/sse/env.sh`.

```bash
export HOME=/userspace/sse
export CONDA_ENVS_DIRS=/userspace/sse/.conda/envs
export CONDA_PKGS_DIRS=/userspace/sse/.conda/pkgs
export PIP_CACHE_DIR=/userspace/sse/cache/pip
export HF_HOME=/userspace/sse/cache/huggingface
source /userspace/sse/miniconda3/etc/profile.d/conda.sh
mkdir -p "$CONDA_ENVS_DIRS" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME"
```

Для старых CLI создавайте отдельную conda-среду на движок. Пример для
Wikontic или RAGU с GigaChat в новой среде. Сначала установите vLLM,
затем зависимости CLI. Для других моделей сверьте версии с README движка.

```bash
engine=wikontic  # или ragu
conda create -y -p "$CONDA_ENVS_DIRS/$engine" python=3.12
conda activate "$CONDA_ENVS_DIRS/$engine"
python -m pip install vllm==0.11.0 transformers==4.57.0 tokenizers==0.22.2 torch==2.8.0
python -m pip install -e ".[judge]" -r "engines/$engine/requirements-cli.txt"
python -c "import $engine, torch; from natural_rag_evals.engine_timing import IndexTimer"
python scripts/validate_repo.py --skip-loaders
python -m unittest discover -s tests/smoke
```

## Общая подача задания

`bash cascade/submit.sh NAME [опции sbatch] -- команда [аргументы...]`

Например, для проверки окружения на вычислительном узле можно вывести версию
Python и путь к интерпретатору.

```bash
bash cascade/submit.sh check-python --partition=a100 --time=00:02:00 -- \
  python -c 'import sys; print(sys.executable, sys.version)'
```

Обёртка создаёт `logs/` до подачи задания и задаёт рабочим каталогом корень
репозитория. Slurm пишет stdout в `logs/%x-%j.log`, stderr в `logs/%x-%j.err`,
где `%x` — имя задания, `%j` — его ID. Передавайте ресурсы до `--`:
Slurm читает директивы только из поданного `job.sh`. Директивы `#SBATCH`
в скрипте после `--` не действуют. Старые пресеты ниже по-прежнему подавайте
напрямую через `sbatch`.

Команда получает аргументы без повторного разбора оболочкой. По умолчанию
`submit.sh` возвращает статус подачи. С опцией `--wait` Slurm дожидается
окончания задания и возвращает его статус.

## LightRAG по HTTP

`job.sh` задаёт `HOME=/userspace/<пользователь>`, включает офлайн-режим
Hugging Face, Transformers, pip и uv. Общие кэши находятся в
`$HOME/cache/cascade`. Старые conda-сценарии подключают функции из `job.sh`
и сохраняют отдельные кэши по `RUN_ID`. Для каждой фазы используется Python
из выбранной conda-среды, включая обёртку `time_phase.py` для GraphRAG-Bench.

Для HTTP-пресета LightRAG подготовьте оба окружения и словарь токенизатора
на login-узле из корня отдельной рабочей копии.

```bash
uv sync --locked
uv sync --locked --project engines/lightrag
export TIKTOKEN_CACHE_DIR="/userspace/$USER/cache/tiktoken"
engines/lightrag/.venv/bin/python -c 'import tiktoken; tiktoken.encoding_for_model("gpt-4o-mini")'
```

[Пресет LightRAG](lightrag/run.sh) запускает Qwen2.5-14B-Instruct и
gte-multilingual-base из `/userspace/kms/models` через заранее установленный
`$HOME/.conda/envs/lightrag/bin/vllm`. На одной GPU отводится 65% памяти
под LLM и 20% под эмбеддер. Для 14B в bf16 выбирайте GPU с 80 ГБ памяти.
Порты на localhost выбираются автоматически. Логи обоих vLLM лежат в
каталоге прогона.

```bash
bash cascade/submit.sh light --partition=a100 --gres=gpu:1 -- bash cascade/lightrag/run.sh
```

[services.sh](services.sh) проверяет PID и готовность каждого vLLM.
LightRAG HTTP ждёт ответа `/health`, oracle — `/v1/models` (30 минут),
остальные пресеты проверяют строку запуска в свежем логе. Таймаут по
умолчанию 45 минут, для GraphRAG-Bench — час. При выходе задание посылает
SIGTERM только запущенным им сервисам и ждёт их завершения. Для старых
пресетов на одном узле по-прежнему нужны разные порты и каталоги логов.

Клиент использует `.venv/bin/python` из корня проекта, HTTP-сервер —
`engines/lightrag/.venv/bin/python`. Пресет фиксирует `bl_tiny`, модели и
режим `hybrid`, создаёт новый каталог `generated/light-<job_id>-*/`,
строит индекс, получает ответы и после остановки сервера считает EM/F1.
Меняйте параметры в пресете. Он переопределяет значения из login-сессии.

## CLI LightRAG и FastGraphRAG с оценкой

Оба пресета подключают `cli_with_judge.sh`. Он поднимает vLLM для LLM и эмбеддера, вызывает канонический
раннер, конвертирует ответы и запускает судью. Все логи, кэши и ответы
изолируются через `RUN_ID`. Эти CLI-пресеты сохранены для старых индексов и
отдельной оценки судьёй; `run_cli.sh` содержат только Slurm-настройки движков.

```bash
sbatch --export=ALL,DATASET_NAME=chegeka \
  cascade/lightrag/run_cli.sh

sbatch --export=ALL,DATASET_NAME=chegeka,BIG_LLM_MODEL=/userspace/kms/models/gpt-oss-20b,BIG_LLM_NAME=gpt-oss-20b \
  cascade/lightrag/run_cli.sh

sbatch --export=ALL,DATASET_NAME=bl,BIG_LLM_MODEL=/userspace/kms/models/LLMs/Qwen2.5-14B-Instruct,BIG_LLM_NAME=Qwen2.5-14B-Instruct \
  cascade/lightrag/run_cli.sh

sbatch --export=ALL,DATASET_NAME=bl_tiny \
  cascade/fast_graphrag/run_cli.sh
```

Движок задаёт путь к пресету. Остальные настройки можно менять через окружение.

| Variable | Назначение |
|---|---|
| `DATASET_NAME` | Каталог в `datasets/` |
| `BIG_LLM_MODEL`, `BIG_LLM_NAME` | Путь и served name основной модели |
| `EMBED_MODEL`, `EMBED_MODEL_NAME`, `EMBEDDING_DIM` | Эмбеддер |
| `JUDGE_MODEL`, `JUDGE_MODEL_NAME` | Судья |
| `NUM_GPUS`, `LLM_MEM_UTIL`, `EMBED_MEM_UTIL` | GPU layout и memory utilization |
| `RUN_ID` | Уникальный идентификатор прогона |
| `LIMIT_DOCS`, `LIMIT_QUESTIONS` | Smoke-срез только для LightRAG |

Окружение индексации выбирается по имени движка
(`lightrag` или `fast_graphrag`). Судья всегда работает в `lightrag`.
При ошибке раннера или конвертации скрипт возвращает код ошибки до запуска судьи.

Для 14B bf16 на 40-ГБ узле memory utilization 0.65 может не оставить места для
KV cache; подберите `LLM_MEM_UTIL` до smoke. Таймаут ожидания vLLM нужен, чтобы
умерший при старте сервер не оставлял job вечно в `Waiting for vLLM`.

## GraphRAG-Bench

Из корня рабочей копии с созданным каталогом `logs/` подайте нужный пресет.

```bash
sbatch cascade/hipporag/graphbench_hipporag.sh
sbatch cascade/lightrag/graphbench_lightrag.sh
sbatch cascade/ragu/graphbench_ragu.sh
```

Внешний репозиторий bond005/GraphRAG-Benchmark задаётся через `GRAPHBENCH_ROOT`.
По умолчанию запускается индексация medical. Для других фаз задайте
`PHASE=query` или `PHASE=all`. HippoRAG и LightRAG загружают BGE локально,
RAGU запускает второй vLLM для эмбеддингов. Для повторного запуска сохраняйте
`BASE_DIR`. **`FRESH=1` удаляет весь каталог `BASE_DIR` перед стартом.**

## RAGU

Универсальный раннер запускает два vLLM для LLM и эмбеддера, строит
файловый индекс и отвечает. Для коротких эталонов включите `SHORT_ANSWERS=1`.

```bash
DATASET_NAME=bioasq SHORT_ANSWERS=1 sbatch "${logs[@]}" cascade/ragu/run_universal_ragu.sh
```

`DO_INDEX=0` использует готовый индекс, `DO_ANSWER=0` останавливается после
сборки. Для smoke задайте `LIMIT_DOCS` и `LIMIT_QUESTIONS`. Модели и окружение
задаются через `BIG_LLM_MODEL`, `BIG_LLM_NAME`, `EMBED_MODEL`,
`EMBED_MODEL_NAME`, `EMBEDDING_DIM` и `CONDA_ENV`. При сравнении с Wikontic
задайте параллелизм RAGU через `OPENAI_RATE_MAX_SIMULTANEOUS`.
По умолчанию `OUTPUT_DIR=generated/ragu_<dataset>`, а `RUN_ID`
содержит имя датасета и модели. Для изоляции прогонов задайте оба значения.

Для oracle используйте [раннер](ragu/oracle_reader.sbatch) и
[оценку](ragu/judge_oracle.sh). Для оценки вариантов есть
[judge_variants.sh](ragu/judge_variants.sh).

## Wikontic

### Подготовка и smoke

На login-узле в окружении Wikontic скачайте Contriever (около 440 МБ)
и статический Qdrant. Сохраните ревизию весов для локальных ответов.
Для тестов задайте отдельные каталоги данных и экспорта. Эти переменные
используют универсальный сценарий и экспортёр.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/contriever', local_dir='/userspace/sse/models/contriever')"
mkdir -p /userspace/sse/qdrant
(cd /userspace/sse/qdrant &&
  curl -fLO https://github.com/qdrant/qdrant/releases/download/v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz &&
  tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz && chmod +x qdrant && ./qdrant --version)
export QDRANT_STORAGE_ROOT="$PROJECT_ROOT/generated/qdrant_storage"
export EXPORT_DIR="$PROJECT_ROOT/generated/index_export"
unset DATASET_PATH RUN_ID QDRANT_STORAGE_ID LIMIT_DOCS
DATASET_NAME=bl_tiny WIKONTIC_MODE=dynamic SMOKE_DOCS=5 \
  bash cascade/submit.sh wiki-tiny --partition=a800 --wait -- bash cascade/wikontic/smoke_index.sh
```

Для [medical](../natural_rag_evals/README.md#оценка-graphrag-benchmark)
заранее подготовьте датасет на login-узле и проверьте выбранный пресет на
его узле. Укажите ресурсы до `--`. Например, для Qwen на ngpu06 выполните

```bash
SCRIPT=launch_wikontic_qwen.sh bash cascade/submit.sh wiki-qwen \
  --partition=a100 --nodelist=ngpu06 --wait -- bash cascade/wikontic/smoke_index.sh
```

[Smoke](wikontic/smoke_index.sh) индексирует `SMOKE_DOCS` документов (по
умолчанию 10) с суффиксом `__smoke` у префикса и хранилища. Повтор с тем же
именем может открыть прежний индекс. Для чистой проверки смените корень
хранилища и используйте свежий каталог результатов. При ненулевом коде
остановитесь. Проверьте `Graph health` в `logs/<RUN_ID>/main.log` и
`index_summary.json` в `generated/<RUN_ID>/<dataset>/<index-model>/`.
Для corpus ожидайте `status=done`, `n_docs` по размеру среза, ненулевые
`llm_calls`, нулевые `failures` и `empty_docs`.

### Индексация и восстановление

Выберите один пресет. Для medical это только индексация `dynamic/corpus`.
Модель и датасет фиксированы, пресеты сбрасывают унаследованные
`DATASET_PATH`, `RUN_ID`, `QDRANT_STORAGE_ID`, `LIMIT_DOCS`. Ориентиры
для последовательного запуска — около суток и 25 тысяч вызовов для medical,
около 4,3 суток для полного MuSiQue.

```bash
sbatch cascade/wikontic/launch_wikontic_gpt.sh   # gpt-oss-20b, ngpu07
sbatch cascade/wikontic/launch_wikontic_meno.sh  # meno-lite-0.1, ngpu05
sbatch cascade/wikontic/launch_wikontic_qwen.sh  # Qwen2.5-7B, ngpu06
```

Для своего датасета используйте [универсальный сценарий](wikontic/run_universal_wikontic.sh).
Он принимает `BIG_LLM_MODEL`, `BIG_LLM_NAME`, `BIG_LLM_PORT`, `WIKONTIC_SCOPE`
и `WIKONTIC_MODE` (по умолчанию `structured`). Для совместимости с экспортом
оставьте имя хранилища равным `RUN_ID`.

```bash
DATASET_NAME=bioasq WIKONTIC_MODE=dynamic DO_ANSWER=0 \
  sbatch "${logs[@]}" cascade/wikontic/run_universal_wikontic.sh
```

**Онтология и оба пресета MuSiQue используют фиксированный
`/userspace/sse/qdrant_storage` даже при заданном `QDRANT_STORAGE_ROOT`.**
До запуска проверьте пути в [build_ontology.sh](wikontic/build_ontology.sh)
и [musique.sh](wikontic/musique.sh). Для изолированной проверки в отдельной
копии укажите в них свой корень. Для нового structured-графа один раз
соберите онтологию, проверьте `logs/build_ontology/main.log` и наличие
`_ontology_base/collections` в выбранном корне. При продолжении используется
уже созданное хранилище. Dynamic работает без онтологии.

```bash
sbatch "${logs[@]}" --wait cascade/wikontic/build_ontology.sh
```

Пресеты MuSiQue индексируют и дают короткие ответы. У каждого свои порты,
префикс, хранилище и каталог результатов `wikontic_musique_<mode>`.

```bash
sbatch cascade/wikontic/musique_wikontic_structured.sh
sbatch cascade/wikontic/musique_wikontic_dynamic.sh
```

- Не запускайте два Qdrant над одним каталогом на NFS. Проверьте владельца
  из `.owner` командой `squeue -j JOBID` и дождитесь завершения записи.
- После сбоя повторите задание с теми же путями. Resume пропускает готовые
  пары `(sample_id, source_text_id)`. Для одних ответов в универсальном
  сценарии задайте `DO_INDEX=0 DO_ANSWER=1`. Время всех попыток смотрите в
  [статистике](../natural_rag_evals/README.md#стоимость-индексации).
- При `empty_docs > 0` ищите `NO TRIPLETS STORED` и `Failed to parse JSON`.
  Повторите индексацию с resume. Даже один сохранённый триплет помечает
  документ готовым. Для частичной записи проверьте список через
  [retry_documents.py](wikontic/retry_documents.py). Только после резервного
  копирования используйте `--apply` для удаления выбранных точек и повторите запуск.
- Для эксперимента с `WIKONTIC_WORKERS>1` выделите новый RUN_ID и отдельное
  хранилище. Сверьте число триплетов с последовательным прогоном.

### Экспорт Wikontic

В той же сессии проверьте корни данных и экспорта. Выберите завершённый
прогон без пустых документов. `ИДЁТ` означает активного владельца,
`running` без него требует проверки и при необходимости resume.

```bash
bash cascade/wikontic/export_index.sh --list
run=wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus
WITH_DATASET=always bash cascade/wikontic/export_index.sh "$run"
```

Можно передать несколько ID или `--all`. Проверьте наличие
`$EXPORT_DIR/<RUN_ID>.tar.gz`. Экспортёр пропускает активного владельца и
индексы без `collection_prefix` в сводке. Архив содержит граф, манифест,
результаты, доступные логи и датасет (по умолчанию только для данных вне git).
Передайте путь к архиву для [локальной проверки и ответов](../engines/wikontic/local/README.md).

## Оценка существующего прогона

Настройте `RAG_ENGINE`, `DATASET_NAME`, `INDEX_MODEL` и `OUTPUT_DIR_NAME`
в блоке настроек `eval_universal.sh`.

```bash
sbatch "${logs[@]}" cascade/eval_universal.sh
```

`OUTPUT_DIR_NAME` — каталог внутри `generated/`, обычно равен RUN_ID. Сценарий
вызывает общие evaluation tools и пишет результаты рядом с ответами.

EM/F1 без GPU и API:

```bash
python natural_rag_evals/evaluation/judge_answers.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/lightrag_bl_tiny \
  --no-judge
```

## Прогресс и длительность фаз

```bash
./cascade/show_progress.sh
python cascade/time_phase.py --help
python natural_rag_evals/index_stats.py generated
```

`show_progress.sh` показывает очередь, живую скорость индексации и результаты.
`time_phase.py` извлекает длительности из логов. `index_stats.py` собирает общие
`index_summary.json`/`index_timing.jsonl`.

## Диагностика

| Симптом | Что проверить |
|---|---|
| Нет логов или PENDING | `sacct -j JOBID --format=JobID,State,ExitCode,Reason%40,Elapsed`, каталог `logs/`, `squeue -u "$USER" -o "%.10i %.12j %.9P %.8T %.10M %.20R"` |
| Ошибка GigaChat `routed_scaling_factor` | Версии Transformers и vLLM в разделе настройки |
| CUDA 11, Ninja, FlashInfer | `VLLM_USE_FLASHINFER_SAMPLER=0` в [job.sh](job.sh) |
| vLLM не готов | `logs/<RUN_ID>/vllm_llm.log`, путь к модели и `LLM_MEM_UTIL`. Загрузка с сетевой ФС может занять 20 минут |
| Нет Contriever | Каталог `CONTRIEVER_PATH`, конфиг, токенизатор и веса |
| Qdrant не стартует или зависает | `logs/<RUN_ID>/qdrant.log`, владелец, свободные порты, `--qdrant-timeout 120` для сетевой ФС |
| Много ошибок на длинных документах | Проверьте лимит контекста vLLM и нарезку корпуса |
