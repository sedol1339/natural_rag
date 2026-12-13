# Общие кластерные сценарии

Сценарии этого каталога предназначены для LightRAG/FastGraphRAG и общей оценки.
RAGU, Wikontic и HippoRAG имеют собственные `engines/<engine>/cluster/`.
Команды запускаются из корня репозитория.

Перед длинным прогоном оцените GPU-часы и риск и выполните маленький smoke.
На NSU cluster используйте только sbatch/srun, без Docker. На compute nodes нет
интернета: модели, Hugging Face cache и все зависимости должны быть подготовлены
заранее. FastGraphRAG требует отдельного окружения из-за конфликтов пинов.

## Universal runner

`run_universal.sh` поднимает vLLM для LLM и эмбеддера, вызывает канонический
раннер, конвертирует ответы и запускает судью. Все логи, кэши и ответы
изолируются через `RUN_ID`.

```bash
mkdir -p logs

sbatch --export=ALL,RAG_ENGINE=lightrag,DATASET_NAME=chegeka \
  natural_rag_evals/cluster/run_universal.sh

sbatch --export=ALL,RAG_ENGINE=lightrag,DATASET_NAME=chegeka,BIG_LLM_MODEL=/userspace/kms/models/gpt-oss-20b,BIG_LLM_NAME=gpt-oss-20b \
  natural_rag_evals/cluster/run_universal.sh

sbatch --export=ALL,RAG_ENGINE=lightrag,DATASET_NAME=bl,BIG_LLM_MODEL=/userspace/kms/models/LLMs/Qwen2.5-14B-Instruct,BIG_LLM_NAME=Qwen2.5-14B-Instruct \
  natural_rag_evals/cluster/run_universal.sh

sbatch --export=ALL,RAG_ENGINE=fast_graphrag,DATASET_NAME=bl_tiny \
  natural_rag_evals/cluster/run_universal.sh
```

`RAG_ENGINE`: `lightrag` или `fast_graphrag`. Основные overrides:

| Variable | Назначение |
|---|---|
| `DATASET_NAME`, `DATASET_PATH` | Датасет |
| `BIG_LLM_MODEL`, `BIG_LLM_NAME` | Путь и served name основной модели |
| `EMBED_MODEL`, `EMBED_MODEL_NAME`, `EMBEDDING_DIM` | Эмбеддер |
| `JUDGE_MODEL`, `JUDGE_MODEL_NAME` | Судья |
| `NUM_GPUS`, `LLM_MEM_UTIL`, `EMBED_MEM_UTIL` | GPU layout и memory utilization |
| `RUN_ID` | Уникальный идентификатор прогона |
| `LIMIT_DOCS`, `LIMIT_QUESTIONS` | Smoke-срез |

Окружение индексации выбирается по имени движка
(`/userspace/sse/.conda/envs/${RAG_ENGINE}`), оценка использует `lightrag` env.
Перед запуском создайте `logs/`: SLURM открывает output/error файлы до начала
сценария.

Для 14B bf16 на 40-ГБ узле memory utilization 0.65 может не оставить места для
KV cache; подберите `LLM_MEM_UTIL` до smoke. Таймаут ожидания vLLM нужен, чтобы
умерший при старте сервер не оставлял job вечно в `Waiting for vLLM`.

## Оценка существующего прогона

Настройте блок переменных `eval_universal.sh` или передайте environment:

```bash
sbatch --export=ALL,RAG_ENGINE=lightrag,DATASET_NAME=chegeka,OUTPUT_DIR_NAME=lightrag_chegeka_Qwen2.5-14B-Instruct \
  natural_rag_evals/cluster/eval_universal.sh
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
./natural_rag_evals/cluster/show_progress.sh
python natural_rag_evals/cluster/time_phase.py --help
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
  cluster guides и увеличенные timeout; этот universal runner Qdrant не поднимает.
