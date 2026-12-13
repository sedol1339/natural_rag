# Wikontic на кластере: полная инструкция

Сравнение Wikontic и RAGU на NSU SLURM: скорость индексации и качество на
musique/bioasq/GraphRAG-Bench. Все команды запускаются из корня репозитория.

Хранилище Wikontic — Qdrant как пользовательский процесс из статического
бинаря. Docker и root на кластере не используются. MongoDB Community не
подходит: Wikontic требует Atlas Vector Search. Все данные и окружения должны
лежать под `/userspace/sse`, не в `/home`.

Перед длинным прогоном назовите цену в GPU-часах и риск. Сначала выполните smoke
на нескольких документах; полный MuSiQue в один поток может занимать около 4.3
суток, graphrag_bench_medical — порядка суток и десятки тысяч LLM-вызовов.

## Состав каталогов

| Сценарий | Что делает |
|---|---|
| `cascade/wikontic/run_universal_wikontic.sh` | Wikontic на любом датасете: Qdrant, vLLM, индекс, ответы |
| `cascade/wikontic/launch_wikontic_gpt.sh` | graphrag_bench_medical × gpt-oss-20b × dynamic × ngpu07 |
| `cascade/wikontic/launch_wikontic_meno.sh` | graphrag_bench_medical × meno-lite-0.1 × dynamic × ngpu05 |
| `cascade/wikontic/launch_wikontic_qwen.sh` | graphrag_bench_medical × Qwen2.5-7B × dynamic × ngpu06 |
| `cascade/wikontic/musique_wikontic_structured.sh` | MuSiQue structured |
| `cascade/wikontic/musique_wikontic_dynamic.sh` | MuSiQue dynamic |
| `cascade/wikontic/smoke_index.sh` | Smoke на том же preset, временный prefix и storage |
| `cascade/wikontic/build_ontology.sh` | Разовая сборка Wikidata ontology |
| `cascade/wikontic/export_index.sh` | Bundle: graph, manifest, timing, dataset, log |
| `cascade/wikontic/retry_documents.py` | Дозапуск отдельных документов |
| `cascade/lightrag/run_cli.sh`, `cascade/fast_graphrag/run_cli.sh` | LightRAG/FastGraphRAG |
| `cascade/eval_universal.sh` | EM/F1, LLM judge, GraphRAG-Bench input |
| `cascade/show_progress.sh` | Очередь, скорость и результаты |
| `cascade/time_phase.py` | Длительность фаз по логам |
| `cascade/ragu/run_universal_ragu.sh` | RAGU |

`launch_wikontic_*.sh` запускаются голым `sbatch`: конфиг зашит внутри, чтобы
случайный `export` в сессии не подменил датасет. Пресеты фиксируют модель,
`dynamic/corpus` и только индексацию. Они сбрасывают унаследованные
`DATASET_PATH`, `RUN_ID`, `QDRANT_STORAGE_ID` и `LIMIT_DOCS`. Для короткой
проверки используйте `smoke_index.sh` с `SMOKE_DOCS`. Универсальные сценарии имеют
блок настроек и допускают env override:

```bash
DATASET_NAME=bioasq WIKONTIC_MODE=dynamic \
  sbatch cascade/wikontic/run_universal_wikontic.sh

sbatch --export=ALL,DATASET_NAME=chegeka,BIG_LLM_MODEL=/userspace/kms/models/gpt-oss-20b,BIG_LLM_NAME=gpt-oss-20b \
  cascade/lightrag/run_cli.sh
```

На одном узле разнесите порты vLLM между заданиями. Каждый сценарий
останавливает только свои процессы.

## Настройка кластера

### 1. Код и каталог логов

```bash
export HOME=/userspace/sse
cd /userspace/sse/natural_rag
git fetch origin
git checkout <branch>
git pull
chmod +x cascade/wikontic/*.sh cascade/*.sh
mkdir -p logs
```

`mkdir -p logs` обязателен. SLURM открывает `#SBATCH --output/--error` до запуска
сценария и не создаёт каталоги. Без `logs/` job падает мгновенно, а `mkdir`
внутри сценария даже не выполняется.

Не экспериментируйте в рабочей копии с живыми прогонами и индексами; для проверок
создавайте отдельный чекаут.

### 2. Файл окружения

```bash
cat > /userspace/sse/env.sh <<'EOF'
export HOME=/userspace/sse
export CONDA_ENVS_DIRS=/userspace/sse/.conda/envs
export CONDA_PKGS_DIRS=/userspace/sse/.conda/pkgs
export PIP_CACHE_DIR=/userspace/sse/cache/pip
export HF_HOME=/userspace/sse/cache/huggingface
source /userspace/sse/miniconda3/etc/profile.d/conda.sh
EOF
mkdir -p /userspace/sse/.conda/envs /userspace/sse/.conda/pkgs \
  /userspace/sse/cache/pip /userspace/sse/cache/huggingface
```

В каждой новой сессии: `source /userspace/sse/env.sh`.

### 3. Модели, диск, ФС и SLURM

```bash
ls /userspace/kms/models/
ls /userspace/kms/models/LLMs/
df -hT /userspace/sse
mount | grep -E "on /userspace"
python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print('bind ok:', s.getsockname())"
sinfo -o "%P %l %N %G %c %m"
sacct -u $(whoami) --format=JobID,JobName%20,NodeList,AllocTRES%40,Elapsed,State -S now-14days
```

По умолчанию используются
`/userspace/kms/models/gigachat-3.1-lightning`,
`/userspace/kms/models/gte-multilingual-base` и
`/userspace/kms/models/LLMs/Qwen2.5-14B-Instruct`. Иначе задайте `BIG_LLM_MODEL`,
`BIG_LLM_NAME`, `EMBED_MODEL` и judge settings.

Нужно не менее 40 ГБ: два окружения с torch/vLLM занимают примерно 25–30 ГБ плюс
индексы. `/userspace` должен быть без `noexec` и на общей сетевой ФС
(NFS/Lustre/GPFS), чтобы индекс был доступен с других узлов. Она медленная:
используется `--qdrant-timeout 120`.

Ноды выделяются целиком, `--gres` не нужен. `#SBATCH --time` намеренно отсутствует
в текущих presets. Docker запрещён, интернета на compute nodes нет.

### 4. Окружения conda

Порядок важен: сначала vLLM фиксирует torch, затем ставятся зависимости CLI.

```bash
source /userspace/sse/env.sh
conda create -y -p /userspace/sse/.conda/envs/wikontic python=3.12
conda activate /userspace/sse/.conda/envs/wikontic
pip install vllm
cd /userspace/sse/natural_rag
pip install -e ".[judge]" -r engines/wikontic/requirements-cli.txt

conda deactivate
conda create -y -p /userspace/sse/.conda/envs/ragu python=3.12
conda activate /userspace/sse/.conda/envs/ragu
pip install vllm
cd /userspace/sse/natural_rag
pip install -e ".[judge]" -r engines/ragu/requirements-cli.txt
```

FastGraphRAG и HippoRAG всегда используют собственные окружения из-за конфликтов
openai/tiktoken. Не объединяйте их с этими env.

Для GigaChat рабочий набор, согласованный с LightRAG:

```bash
pip install "vllm==0.11.0" "transformers==4.57.0" \
  "tokenizers==0.22.2" "torch==2.8.0"
```

Выполните в Wikontic и RAGU env. Transformers 5 и huggingface_hub 1 строго
валидируют `config.json` и падают на `routed_scaling_factor expected float, got
int`; transformers 4.57 сохраняет совместимый стек. Flashinfer с новым vLLM может
JIT-компилировать CUDA kernels системным CUDA 11; в jobs установлен
`VLLM_USE_FLASHINFER_SAMPLER=0`.

Проверка окружений без импорта engine adapters:

```bash
conda activate /userspace/sse/.conda/envs/wikontic
python -c "import wikontic, torch, qdrant_client; from natural_rag_evals.engine_timing import IndexTimer; print('wikontic env OK, cuda:', torch.cuda.is_available())"

conda activate /userspace/sse/.conda/envs/ragu
python -c "import ragu; from natural_rag_evals.engine_timing import IndexTimer; print('ragu env OK')"
```

Тестовый vLLM на выделенном GPU:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve \
  /userspace/kms/models/gigachat-3.1-lightning \
  --served-model-name test --port 18000 --max-model-len 4096 \
  --gpu-memory-utilization 0.3
```

Загрузка весов по сетевой ФС и torch.compile могут занимать около 20 минут.

### 5. Contriever

На compute nodes установлен `TRANSFORMERS_OFFLINE=1`, поэтому веса обязаны быть
локальными:

```bash
source /userspace/sse/env.sh
conda activate /userspace/sse/.conda/envs/wikontic
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/contriever', local_dir='/userspace/sse/models/contriever')"
ls -la /userspace/sse/models/contriever
```

Нужны config, tokenizer и веса (`pytorch_model.bin` или `model.safetensors`),
суммарно около 440 МБ.

### 6. Qdrant

```bash
mkdir -p /userspace/sse/qdrant
cd /userspace/sse/qdrant
curl -L -O https://github.com/qdrant/qdrant/releases/download/v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz
tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz
chmod +x ./qdrant
./qdrant --version
```

Musl build статический, root не нужен. Конфиг не требуется: jobs задают настройки
через environment.

Проверка на свободном порту:

```bash
cd /tmp
QDRANT__SERVICE__HTTP_PORT=16999 QDRANT__STORAGE__STORAGE_PATH=/tmp/qtest \
  /userspace/sse/qdrant/qdrant > /tmp/qdrant_test.log 2>&1 &
qdrant_pid=$!
trap 'kill "$qdrant_pid" 2>/dev/null || true' EXIT
sleep 8
curl -sf http://127.0.0.1:16999/healthz
kill "$qdrant_pid"
trap - EXIT
```

### 7. Статические проверки

```bash
cd /userspace/sse/natural_rag
python scripts/validate_repo.py --skip-loaders
python examples/legacy_smoke.py --dry-run
```

Они не заменяют GPU smoke: последний проверяет реальный preset, vLLM, offline
contriever, prefixes, parsing и целостность графа.

## Smoke перед очередью

`smoke_index.sh` выполняет тот же preset, который пойдёт в очередь, с временными
`<RUN_ID>__smoke` prefix и storage. Он не отправляет себя в SLURM; запускайте на
выделенной GPU-ноде через `srun`:

```bash
cd /userspace/sse/natural_rag
srun -p a100 -w ngpu06 bash -c \
  'SCRIPT=launch_wikontic_qwen.sh ./cascade/wikontic/smoke_index.sh'
```

По умолчанию индексируются 10 документов (`SMOKE_DOCS`). Ненулевой код означает,
что полный прогон ставить нельзя. Смотрите `Graph health`, `NO TRIPLETS STORED`,
`Failed to parse JSON` и `ИНДЕКС НЕПРИГОДЕН`.

Можно также отправить короткий универсальный job:

```bash
DATASET_NAME=bl_tiny WIKONTIC_MODE=dynamic LIMIT_DOCS=5 WIKONTIC_WORKERS=1 \
  sbatch cascade/wikontic/run_universal_wikontic.sh
squeue -u $(whoami)
```

В конце проверьте `index_summary.json`: `status=done`, `n_docs` равно срезу,
`llm_calls` заметно больше числа документов, `failures=0`.

## Онтология для structured

```bash
sbatch cascade/wikontic/build_ontology.sh
tail -f logs/build_ontology/main.log
ls /userspace/sse/qdrant_storage/_ontology_base/collections
```

LLM не поднимается: contriever эмбеддит aliases из Wikidata mappings. Готовая
ontology копируется в structured-прогоны, поэтому сборка одноразовая.

## Основные прогоны

Только индексация (`DO_ANSWER=0`):

```bash
DATASET_NAME=musique WIKONTIC_MODE=structured DO_ANSWER=0 \
  sbatch cascade/wikontic/run_universal_wikontic.sh

DATASET_NAME=musique WIKONTIC_MODE=dynamic DO_ANSWER=0 \
  sbatch cascade/wikontic/run_universal_wikontic.sh

DATASET_NAME=bioasq WIKONTIC_MODE=dynamic DO_ANSWER=0 \
  sbatch cascade/wikontic/run_universal_wikontic.sh

DATASET_NAME=graphrag_bench_medical WIKONTIC_MODE=dynamic DO_ANSWER=0 \
  sbatch cascade/wikontic/run_universal_wikontic.sh
```

Structured требует готовой ontology. Для GraphRAG-Bench сначала на login node:

```bash
source /userspace/sse/env.sh
conda activate /userspace/sse/.conda/envs/ragu
cd /userspace/sse/natural_rag
python natural_rag_evals/evaluation/prepare_graphrag_bench.py --domain medical
```

Документы режутся по границам абзацев (`--max-doc-chars`, default 4000), потому
что у Wikontic нет chunker.

После каждого прогона:

```bash
grep -c "NO TRIPLETS STORED" logs/<RUN_ID>/main.log
python -c "import json,glob; [print(f, json.load(open(f))['empty_docs']) for f in glob.glob('generated/<RUN_ID>/**/index_summary.json', recursive=True)]"
```

`empty_docs > 0` — документы отработали без ошибки, но не записали граф. Повторный
sbatch с resume их переберёт.

### MuSiQue

Оба пресета запускают `musique.sh` с индексацией и короткими ответами.
Для первого запуска structured подготовьте `_ontology_base/collections`
через `build_ontology.sh`. При resume используется уже созданное хранилище.
Режим dynamic работает без онтологии.

```bash
sbatch cascade/wikontic/musique_wikontic_structured.sh
sbatch cascade/wikontic/musique_wikontic_dynamic.sh
```

У них разные vLLM ports, Qdrant storage, collection prefixes и output dirs.
Если очередь узкая, запускайте по одному.

### RAGU для сравнения

```bash
DATASET_NAME=bioasq SHORT_ANSWERS=1 \
  sbatch cascade/ragu/run_universal_ragu.sh

DATASET_NAME=musique SHORT_ANSWERS=1 \
  sbatch cascade/ragu/run_universal_ragu.sh
```

RAGU использует файловый индекс и не разделяет Qdrant storage с Wikontic.

## Наблюдение и resume

```bash
./cascade/show_progress.sh
wc -l generated/<RUN_ID>/<dataset>/<index-model>/index_timing.jsonl
```

`index_summary.json` пишется со статусом `running` сразу;
`natural_rag_evals/index_stats.py` пересчитывает живые `s/doc`, `docs/min` и ETA
по timing JSONL.

После сбоя поставьте тот же sbatch снова: resume пропускает готовые
`(sample_id, source_text_id)`. Суммарное время считайте по `index_timing.jsonl`,
а не по одному job.

`WIKONTIC_WORKERS=1` соответствует последовательному апстриму. Для отдельного
parallel benchmark используйте другой `RUN_ID` и storage, затем сверьте число
триплетов: thread safety aligner и inference DB не заявлена.

## Экспорт и локальные ответы

```bash
./cascade/wikontic/export_index.sh --list
./cascade/wikontic/export_index.sh <RUN_ID>
```

Bundle содержит Qdrant storage, `manifest.json`, timing, dataset при необходимости
и `main.log.gz`. Живой job не экспортируется, о неполном индексе выводится
предупреждение. Dataset обязателен: ответы нумеруются по позиции вопроса.

```bash
mkdir -p ~/wikontic_bundles
scp 'sse@<кластер>:/userspace/sse/index_export/<RUN_ID>.tar.gz' \
  ~/wikontic_bundles/
```

Далее строго в порядке validate → hop depth → preflight → paid answers:
[локальная инструкция](../../engines/wikontic/local/README.md). Неверный prefix не падает, а даёт
пустые ответы; preflight ловит это до первого платного запроса.

## Оценка и таблицы

Настройки `cascade/eval_universal.sh`:

```bash
RAG_ENGINE="wikontic"
DATASET_NAME="musique"
INDEX_MODEL="gigachat-3.1-lightning"
OUTPUT_DIR_NAME="wikontic_musique_structured"
JUDGE_MODEL="/userspace/kms/models/LLMs/Qwen2.5-14B-Instruct"
JUDGE_MODEL_NAME="Qwen2.5-14B-Instruct"
```

```bash
sbatch cascade/eval_universal.sh
```

`OUTPUT_DIR_NAME` — имя каталога в `generated/`, оно же RUN_ID. Для универсального
Wikontic это обычно `wikontic_<dataset>_<model>_<mode>_<scope>`, для RAGU —
`ragu_<dataset>_<model>`.

Бесплатные EM/F1 на login node:

```bash
python natural_rag_evals/evaluation/judge_answers.py \
  --dataset-path datasets/musique \
  --output-dir generated/wikontic_musique_structured \
  --index-model gigachat-3.1-lightning --no-judge
```

Итоговая стоимость индексации:

```bash
python natural_rag_evals/index_stats.py generated
python natural_rag_evals/index_stats.py generated --format csv --out index_stats.csv
```

Общий `natural_rag_evals/engine_timing.py` делает wall-time, docs/min, LLM calls и
tokens сопоставимыми. RAGU обычно пишет одну timing-строку на корпус, Wikontic —
по строке на документ.

## Хранилище и изоляция

Qdrant хранит индекс на диске и журналирует операции в WAL. Изоляция двухуровневая:

1. `engines/wikontic/wikontic_prefix.py` добавляет collection prefix, чтобы
   несколько графов не смешивались в одном Qdrant.
2. У каждого прогона своя storage-директория. Два Qdrant поверх одной директории
   на NFS могут повредить данные из-за ненадёжных блокировок.

`.owner` содержит `SLURM_JOB_ID`: job не стартует поверх живого владельца, stale
owner перехватывается автоматически. Порт выбирается свободным, при выходе скрипт
останавливает свои процессы по PID и ждёт завершения Qdrant перед удалением
своего файла `.owner`.

## Scope графа

- `corpus`: один граф, `sample_id=None`, реальный RAG-режим.
- `per_sample`: отдельный граф на вопрос с фильтрацией по `sample_id`, как в
  опубликованной Wikontic QA-оценке. Для дедуплицированного MuSiQue берутся gold
  docs и детерминированные distractors до `WIKONTIC_PER_SAMPLE_DOCS`.

В per_sample единиц индексации больше, чем документов корпуса; скорость scope
напрямую не сравнивается.

## Что делать, если

| Симптом | Причина и действие |
|---|---|
| Job падает мгновенно, логов нет | Создайте `logs/`; проверьте `sacct -j <JOBID> --format=JobID,State,ExitCode,Reason%40,Elapsed` |
| PENDING | `squeue -u $(whoami) -o "%.10i %.12j %.9P %.8T %.10M %.20R"`; проверьте partition/nodelist и свободные ноды |
| `routed_scaling_factor expected float, got int` | Transformers 5; верните согласованный 4.57 stack |
| CUDA 11 / Ninja / flashinfer error | Проверьте `VLLM_USE_FLASHINFER_SAMPLER=0`; при необходимости удалите flashinfer из отдельного env |
| `ResponseHandlingException` при payload index | Медленная сетевая ФС; сохраните/увеличьте `--qdrant-timeout 120`, посмотрите `qdrant.log` |
| `NO TRIPLETS STORED`, `empty_docs > 0` | JSON модели не распарсился или она ушла в цикл; повторный sbatch с resume добирает документы |
| Пустые локальные ответы | До API: `validate_index.py`, `measure_hop_depth.py`, `answer_from_index.py --preflight-only`; сверьте manifest/prefix/storage |
| `Qdrant died on startup` | `logs/<RUN_ID>/qdrant.log`; часто storage занят живым job |
| Storage занят живым job NNN | `squeue -j NNN`; `.owner` удаляйте только после подтверждения, что владелец мёртв |
| `Waiting for vLLM` | `logs/<RUN_ID>/vllm_llm.log`; нехватка GPU memory — снизьте `LLM_MEM_UTIL` или увеличьте `NUM_GPUS` |
| `contriever not found` | `HF_MODEL_PATH` должен указывать на скачанные веса |
| `llm_calls: 0` | Не подключён счётчик клиента |
| Много failed docs | Документ целиком превышает контекст; режьте dataset или увеличивайте `--max-model-len` |
| Ответов меньше вопросов | Повторите с `DO_INDEX=0`; готовые ответы пропускаются |

## Ограничения сравнения

1. У Wikontic зафиксирован contriever, RAGU использует выбранный OpenAI-compatible
   эмбеддер. Контролируемая переменная — LLM.
2. У RAGU `--short-answers` заменяет prompt template, у Wikontic дописывает
   инструкцию к вопросу.
3. Default answer path — `answer_question_with_llm`; опубликованная оценка
   Wikontic использует `answer_with_qa_collapsing` (`WIKONTIC_QA_COLLAPSING=1`).
4. Основной замер Wikontic последовательный, RAGU асинхронен
   (`OPENAI_RATE_MAX_SIMULTANEOUS`, default 10): сравниваются движки как есть,
   это нужно оговорить.
5. В статье EACL 2026 QA измерялось на графах примерно из 20 абзацев одного sample
   с фильтрацией `sample_id`, на 200 samples MuSiQue. Corpus scope там не
   измерялся.
