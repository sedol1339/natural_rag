# Общие кластерные сценарии

Общие сценарии запускают LightRAG и FastGraphRAG, оценивают ответы и показывают
прогресс. Пресеты лежат в `cascade/<engine>/` для HippoRAG, LightRAG, RAGU и
[Wikontic](wikontic/README.md). Запускайте команды из корня репозитория.
Сценарии Каскада не входят в wheel клиента.

Перед длинным прогоном оцените GPU-часы и риск и выполните маленький smoke.
На NSU cluster используйте только sbatch/srun, без Docker. На compute nodes нет
интернета: модели, Hugging Face cache и все зависимости должны быть подготовлены
заранее. FastGraphRAG требует отдельного окружения из-за конфликтов пинов.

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

## Окружение задания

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
изолируются через `RUN_ID`.

```bash
mkdir -p logs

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
Перед запуском создайте `logs/`: SLURM открывает output/error файлы до начала
сценария.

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

## Оценка существующего прогона

Настройте `RAG_ENGINE`, `DATASET_NAME`, `INDEX_MODEL` и `OUTPUT_DIR_NAME`
в блоке настроек `eval_universal.sh`.

```bash
sbatch cascade/eval_universal.sh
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

## Типичные ошибки

- Нет мгновенного лога после sbatch: проверьте наличие `logs/`, затем `sacct`.
- vLLM не стартует: смотрите `logs/<RUN_ID>/vllm_llm.log` и memory utilization.
- Model/config не найден: compute node offline, путь должен указывать на общую ФС.
- Конфликт openai/tiktoken после установки: FastGraphRAG попал в общее окружение;
  пересоздайте отдельный env.
- Медленные Qdrant/FS операции в других движках: используйте их специализированные
  инструкции и увеличенные таймауты.
