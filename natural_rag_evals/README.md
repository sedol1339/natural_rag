# Общая инфраструктура запуска и оценки

`natural_rag_evals` — устанавливаемый Python-пакет с HTTP-клиентом,
раскладкой результатов, таймингом, оценкой и кластерными
оркестраторами. Он зависит только от `natural_rag` и внешних библиотек; код
конкретных движков находится в `engines/`.

Все команды ниже запускаются из корня репозитория.

## Модули

| Путь | Назначение |
|---|---|
| `natural_rag_evals/engine_api.py` | HTTP-клиент |
| `natural_rag_evals/run_layout.py` | `resolve_run_dirs`, `sanitize_model_name`, `dataset_name_from_path` |
| `natural_rag_evals/engine_timing.py` | `IndexTimer`, `index_timing.jsonl`, `index_summary.json` |
| `natural_rag_evals/endpoint_guard.py` | Проверка HTTP endpoint |
| `natural_rag_evals/index_stats.py` | Сводная таблица стоимости индексации |
| `natural_rag_evals/report_results.py` | Сборка итогового отчёта по прогону |
| `natural_rag_evals/evaluation/` | Преобразование ответов, EM/F1 и LLM-судьи |
| `natural_rag_evals/cluster/` | Общие SLURM-сценарии для LightRAG/FastGraphRAG и оценки |

Примеры импортов:

```python
from natural_rag_evals.engine_api import EngineClient
from natural_rag_evals.run_layout import resolve_run_dirs
from natural_rag_evals.engine_timing import IndexTimer
from natural_rag_evals.endpoint_guard import assert_http_url
```

Корневой `natural_rag_evals/__init__.py` не импортирует оценочные сценарии и их
необязательные зависимости.

## Общие аргументы раннеров

Точный список зависит от движка; общие соглашения такие:

| Аргумент | Env | Назначение |
|---|---|---|
| `--dataset-path` | `DATASET_PATH` | Каталог YAML-датасета |
| `--output-dir` | `OUTPUT_DIR` | Корень результатов прогона |
| `--build-index` / `--no-build-index` | `BUILD_INDEX` | Построение индекса |
| `--answer` / `--no-answer` | `ANSWER` | Генерация ответов |
| `--force` | `FORCE` | Перезапись готовых ответов |
| `--index-model` | `INDEX_MODEL` | Метка модели, построившей индекс |
| `--short-answers` | `SHORT_ANSWERS` | Терсный ответ для коротких эталонов |
| `--openai-base-url` | `OPENAI_BASE_URL` | OpenAI-совместимый LLM endpoint |
| `--embed-base-url` | `EMBED_BASE_URL` | Отдельный embedding endpoint |
| `--openai-api-key` | `OPENAI_API_KEY` | API key |
| `--limit-docs`, `--limit-questions` | `LIMIT_DOCS`, `LIMIT_QUESTIONS` | Ограничение smoke-среза |

Результаты размещаются единообразно:

```text
<output-dir>/<dataset-name>/[<index-model>/
├── index/
├── answers/<i>.txt
├── index_timing.jsonl
└── index_summary.json
```

`answers/<i>.txt` нумеруются по позиции вопроса в датасете. При переносе индекса
нужно переносить и исходный датасет: другой порядок вопросов молча сдвинет всю
оценку.

## Быстрые проверки

```bash
python scripts/validate_repo.py --skip-loaders
python examples/legacy_smoke.py --dry-run
```

`examples/legacy_smoke.py` без `--dry-run` запускает настоящие движки.
Выберите сценарии одного движка через `--scripts` и его интерпретатор через
`--python`. Для запуска нужны API keys и модели.

## EM/F1 и LLM-судья

Для LLM-судьи установите `uv sync --locked --extra judge`. Если судья работает
в уже подготовленном окружении движка, установите туда `uv pip install -e ".[judge]"`.

`judge_answers.py` читает `answers/<i>.txt` любого движка по общей раскладке:

```bash
python natural_rag_evals/evaluation/judge_answers.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/ragu_bl_tiny \
  --no-judge
```

Без `--no-judge` добавляется LLM accuracy и пишется `eval_results.json`:

```bash
python natural_rag_evals/evaluation/judge_answers.py \
  --dataset-path datasets/musique \
  --output-dir generated/wikontic_musique \
  --index-model gigachat \
  --judge-model Qwen2.5-14B-Instruct
```

Если в вопросах есть `question_type`, отчёт группируется по нему;
`--group-by ''` отключает группировку. EM/F1 полезны как бесплатная проверка
осмысленности ответов до платного судьи, но не заменяют официальные метрики
GraphRAG-Benchmark.

Для старого протокола «JSON ответов → отдельный судья»:

```bash
python natural_rag_evals/evaluation/convert_answers.py \
  --dataset-name multiq \
  --answers-dir generated/lightrag_multiq/multiq/answers

python natural_rag_evals/evaluation/jsonl_llm_judge_evaluate.py \
  --dataset-name multiq \
  --answers-dir generated/lightrag_multiq/multiq/answers \
  --judge-model Qwen2.5-14B-Instruct
```

Ответчик должен быть общим для сравниваемых движков (в исследовании —
`gpt-4o-mini`), а судья — другой моделью (`gemini-3-flash-preview`), чтобы не
оценивать генератор его собственными суждениями.

## Оценка GraphRAG-Benchmark

Сначала подготовьте вход для внешнего
[GraphRAG-Benchmark](https://github.com/bond005/GraphRAG-Benchmark):

```bash
python natural_rag_evals/evaluation/build_graphrag_bench_input.py \
  --dataset-path datasets/bioasq \
  --output-dir generated/ragu_bioasq \
  --index-model gpt-oss-20b
# → generated/ragu_bioasq/bioasq/gpt-oss-20b/graphrag_bench_input.json
```

Каждая запись содержит `id`, `question`, `source`, `context`, `evidence`,
`question_type`, `generated_answer`, `ground_truth`. Строка `with retrieved
context: N/M` должна показывать непустой контекст, если планируются retrieval
метрики и faithfulness.

Затем из отдельного чекаута GraphRAG-Benchmark, в его окружении:

```bash
export LLM_API_KEY="..."
python -m Evaluation.generation_eval --mode API \
  --model gemini-3-flash-preview \
  --base_url "https://api.vsellm.ru/v1" \
  --embedding_model text-embedding-3-small \
  --embedding_base_url "https://api.vsellm.ru/v1" \
  --data_file <path>/graphrag_bench_input.json \
  --output_file <path>/generation_results.json \
  --detailed_output

python -m Evaluation.retrieval_eval --mode API \
  --model gemini-3-flash-preview \
  --base_url "https://api.vsellm.ru/v1" \
  --data_file <path>/graphrag_bench_input.json \
  --output_file <path>/retrieval_results.json
```

| `question_type` | Метрики generation eval |
|---|---|
| Fact Retrieval | `rouge_score`, `answer_correctness` |
| Complex Reasoning | `rouge_score`, `answer_correctness` |
| Contextual Summarize | `answer_correctness`, `coverage_score` |
| Creative Generation | `answer_correctness`, `coverage_score`, `faithfulness` |

`retrieval_eval` считает `context_relevancy` и `evidence_recall`. Для
GraphRAG-Bench не используйте `--short-answers`: терсный формат занижает
Coverage у типов Contextual Summarize и Creative Generation.
Для MuSiQue, BioASQ и 2WikiMultihopQA используйте `--short-answers` при
сравнении с короткими эталонами по ROUGE-L. Сравнивайте прогоны с одинаковым
форматом ответа. Для `context_relevancy`, `evidence_recall` и `faithfulness`
проверьте, что сравниваемые прогоны сохранили retrieval-контекст для одних и
тех же вопросов.

Исходные внешние датасеты GraphRAG-Bench подготавливаются отдельно:

```bash
uv sync --locked --extra benchmarks
python natural_rag_evals/evaluation/prepare_graphrag_bench.py --domain medical
```

Скрипт режет слишком длинные документы по границам абзацев
(`--max-doc-chars`, по умолчанию 4000), что особенно важно для движков без
собственного chunker.

### YandexGPT как судья

`natural_rag_evals/evaluation/judge_yandex.py` подменяет класс эмбеддингов и
запускает тот же `Evaluation.generation_eval`: Yandex принимает по одному
тексту и требует float-эмбеддинги. Используйте `PASS=yandex`, чтобы результаты
писались в `eval_results_yandex_*.json` и не смешивались с обычным судьёй.
Сравнивайте варианты только внутри одного судьи: абсолютные оценки YandexGPT и
Gemini несопоставимы из-за разных эмбеддингов.

Полный пример обёртки — в [RAGU local guide](../engines/ragu/local/README.md#судья-yandexgpt).

## Итоговые отчёты

```bash
python natural_rag_evals/report_results.py \
  --output-dir generated/<RUN_ID>__gpt-4o-mini \
  --dataset-path datasets/graphrag_bench_medical \
  --index-model gpt-oss-20b \
  --hop-depth <N>
```

Сборщик включает доступные результаты генерации, retrieval и EM/F1. Можно
собрать отчёт по одному `eval_results.json` после офлайн-оценки. Модели
ответчика и судьи задаются через `--answer-model` и `--judge-model`.
Для Wikontic-специфичной интерпретации отказов используется отдельный
`engines/wikontic/local/report_refusals.py`; общий отчёт его не импортирует.

## Стоимость индексации

Раннеры с общим `IndexTimer` пишут:

- `index_timing.jsonl`: `doc_id`, `chars`, `seconds`, `cumulative_seconds`;
- `index_summary.json`: `wall_seconds`, `docs_per_min`, `chars_per_sec`,
  `llm_calls`, `llm_calls_per_doc`, `prompt_tokens`, `completion_tokens`,
  `failures`.

RAGU индексирует корпус одним вызовом и обычно пишет одну timing-строку;
Wikontic пишет строку на документ. Сводка по всем прогонам:

```bash
python natural_rag_evals/index_stats.py generated
python natural_rag_evals/index_stats.py generated --format csv --out index_stats.csv
```

После `--resume` колонки `seen`, `docs` и `wall_h` относятся к последней
сессии. `tries` и `tot_h` суммируют попытки и время обработки документов по
всем сессиям из `index_timing.jsonl`. Покрытие графа смотрите в `in_graph`,
если движок записал `empty_docs`.

При сравнении последовательной и асинхронной индексации указывайте
параллелизм рядом с wall-clock временем и приводите LLM-вызовы и токены на
документ при сопоставимом покрытии. Счётчик RAGU подключается к клиенту по
возможности. Если при LLM-индексации `llm_calls` равен нулю, проверьте
подключение счётчика на коротком прогоне перед сравнением.

## Кластер

Общие сценарии:

| Сценарий | Назначение |
|---|---|
| `natural_rag_evals/cluster/run_universal.sh` | LightRAG/FastGraphRAG: vLLM, индекс, ответы, судья |
| `natural_rag_evals/cluster/eval_universal.sh` | EM/F1, LLM judge, вход GraphRAG-Benchmark |
| `natural_rag_evals/cluster/show_progress.sh` | Очередь, скорость индексации и результаты |
| `natural_rag_evals/cluster/time_phase.py` | Длительность фаз по логам |

См. [cluster/README.md](cluster/README.md). Пресеты RAGU и Wikontic лежат в
соответствующих `engines/<engine>/cluster/`.
