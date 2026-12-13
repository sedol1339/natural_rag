# Ответы и оценка Wikontic на своей машине (Ubuntu)

Кластер строит графы; индексы вывозятся бандлами, ответы генерируются через API,
оценка выполняется локально. Все команды запускаются из корня репозитория.

Протокол сравнения: общий ответчик `gpt-4o-mini` изолирует качество построения
графа, судья — другая модель `gemini-3-flash-preview`.

Обязательный порядок перед платной генерацией:

1. проверить распакованный бандл;
2. подобрать безопасный `--hop-depth`;
3. запустить `answer_from_index.py --preflight-only` без обращений к API;
4. только затем генерировать ответы.

## 1. Окружение

```bash
pip install -e ".[judge]" -r engines/wikontic/requirements-cli.txt
```

### Contriever

`facebook/contriever` загружается внутрь процесса Wikontic; отдельный сервер и
vLLM не нужны. Явно скачайте веса:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/contriever', local_dir='models/contriever')"
```

Это около 440 МБ, 110M параметров. Модель нужна и при `--no-build-index`, потому
что aligner создаётся в конструкторе pipeline. Веса обязаны совпадать с весами
кластерной индексации: другая ревизия не вызовет явной ошибки, но запросы попадут
в другое embedding space и retrieval тихо ухудшится.

```bash
export HF_MODEL_PATH=models/contriever
export WIKONTIC_DEVICE=cuda
export OPENAI_BASE_URL=https://api.vsellm.ru/v1
export OPENAI_API_KEY=<ключ>
```

### Qdrant

Нужен статический бинарь той же линии, что на кластере; root не требуется:

```bash
curl -L -O https://github.com/qdrant/qdrant/releases/download/v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz
tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz
chmod +x ./qdrant
./qdrant --version
```

Вручную запускать его не нужно: `answer_from_index.py` и `validate_index.py`
поднимают Qdrant на свободном порту над storage конкретного бандла и завершают
его на выходе. Путь можно переопределить через `QDRANT_BIN`/`--qdrant-bin`.

## 2. Экспорт индексов с кластера

Забирайте прогоны по одному по мере готовности:

```bash
./engines/wikontic/cluster/export_index.sh --list
```

Колонки: статус, число документов, пустых документов, размер и RUN_ID.

- `done` — прогон завершён.
- `ИДЁТ <job>` — Qdrant ещё пишет, экспорт такого каталога блокируется.
- `running` без живого job — неполный индекс; повторный sbatch с resume может
  дособрать его.
- `ПУСТЫХ > 0` — документы завершились без ошибки, но не попали в граф. Доберите
  их повторным sbatch до экспорта.

Экспорт одного или нескольких прогонов:

```bash
./engines/wikontic/cluster/export_index.sh \
  wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus

./engines/wikontic/cluster/export_index.sh \
  wikontic_graphrag_bench_medical_Qwen2.5-7B-Instruct_dynamic_corpus \
  wikontic_graphrag_bench_medical_meno-lite-0.1_dynamic_corpus
```

`--all` экспортирует всё. Архивы появляются в `/userspace/sse/index_export/`.
Скрипт предупреждает о неполном индексе и не трогает storage живого job.

| Содержимое bundle | Зачем |
|---|---|
| `manifest.json` | mode, scope, collection prefix, модель индексации |
| `qdrant_storage/<RUN_ID>/` | Граф |
| `generated/<RUN_ID>/` | `index_summary.json`, `index_timing.jsonl` |
| `datasets/<name>/` | Исходный датасет, если его нет в git |
| `main.log.gz` | Диагностика `NO TRIPLETS STORED` |

Датасет обязателен: `answers/<i>.txt` нумеруются по позиции вопроса. Другой
порядок вопросов молча сдвинет ответы и сделает оценку бессмысленной.

```bash
mkdir -p ~/wikontic_bundles
scp 'sse@<кластер>:/userspace/sse/index_export/*.tar.gz' ~/wikontic_bundles/
cd ~/wikontic_bundles
for f in *.tar.gz; do tar xzf "$f"; done
```

Каждый бандл распаковывается в отдельный каталог и несёт собственные graph,
manifest и dataset.

## 3. Проверка бандла

До любых платных запросов:

```bash
python engines/wikontic/local/validate_index.py \
  --bundle ~/wikontic_bundles/<RUN_ID>
```

Скрипт поднимает Qdrant, считает покрытие справочников и возвращает ненулевой код
для негодного индекса. Не переходите к генерации после failed validation.

## 4. Подбор глубины обхода

`answer_question_with_llm` разворачивает `hop_depth` хопов от связанных сущностей
и помещает всё достигнутое в один prompt без top-k. Default 5 безопасен только
для небольших per-sample графов; на corpus graph он может отправить весь граф и
получить непрозрачный `400 Request failed`.

```bash
python engines/wikontic/local/measure_hop_depth.py \
  --bundle ~/wikontic_bundles/<RUN_ID>
```

Используйте напечатанный `БЕЗОПАСНЫЙ МИНИМУМ: --hop-depth N`.

Измеряйте каждый бандл отдельно: связность графов разных builder models сильно
различается. Смотрите на строку ХАБ, а не только на перцентили: случайные seeds
обычно периферийны, а реальные вопросы попадают в hubs. В одном прошлом прогоне
ни один случайный seed не превышал лимит на hop 2, а hub `cancer` один давал
116007 токенов и ронял генерацию.

## 5. Preflight без API

```bash
python engines/wikontic/local/answer_from_index.py \
  --bundle ~/wikontic_bundles/<RUN_ID> \
  --preflight-only
```

Preflight печатает число точек в каждой коллекции и план прогона. Он проверяет,
что manifest, prefix и storage соответствуют друг другу. Неверный prefix сам по
себе не падает: Wikontic просто ничего не находит и генерирует пустые ответы на
весь датасет, потратив API-бюджет.

Mode, scope, collection prefix и builder model берутся из manifest. Не вводите
их вручную. Руками задаются answer model и измеренный hop depth.

## 6. Ответы

```bash
python engines/wikontic/local/answer_from_index.py \
  --bundle ~/wikontic_bundles/wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus \
  --model gpt-4o-mini --hop-depth <N>

python engines/wikontic/local/answer_from_index.py \
  --bundle ~/wikontic_bundles/wikontic_graphrag_bench_medical_Qwen2.5-7B-Instruct_dynamic_corpus \
  --model gpt-4o-mini --hop-depth <N>

python engines/wikontic/local/answer_from_index.py \
  --bundle ~/wikontic_bundles/wikontic_graphrag_bench_medical_meno-lite-0.1_dynamic_corpus \
  --model gpt-4o-mini --hop-depth <N>
```

Для GraphRAG-Bench не используйте `--short-answers`: Contextual Summarize и
Creative Generation оцениваются по Coverage, terse prompt занижает их по формату.
Для musique/bioasq короткие эталоны требуют `--short-answers`; verbose-панель
запускайте в другой `--output-dir`, чтобы готовые файлы не были пропущены.

Результат:

```text
generated/<RUN_ID>__gpt-4o-mini/<dataset>/<builder-model>/answers/
├── <i>.txt
└── <i>.context.json
```

Answer model в output path обязателен, иначе ответы разных моделей поверх одного
графа затрут друг друга. Повторный запуск пропускает готовые ответы и досчитывает
недостающие; `--force` перегенерирует всё.

Для успешных ответов `--save-context` сохраняет опорные триплеты и их число
`n_triplets` в `<i>.context.json`. При пустом ответе смотрите `Empty answer:`
в логе обычного режима. Если `supporting_triplets=0`, проверьте покрытие графа
и retrieval. Если триплеты есть, проверьте их содержимое и поле `reply`.
Вопрос без сохранённого ответа будет повторён при следующем запуске.

## 7. Оценка

### Бесплатная проверка

```bash
python natural_rag_evals/evaluation/judge_answers.py \
  --dataset-path datasets/graphrag_bench_medical \
  --output-dir generated/wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus__gpt-4o-mini \
  --index-model gpt-oss-20b \
  --no-judge
```

EM, token-F1 и разбивка по `question_type` быстро показывают, осмысленны ли
ответы. Это не замена официальным GraphRAG-Benchmark метрикам.

### Официальная оценка GraphRAG-Bench

```bash
python natural_rag_evals/evaluation/build_graphrag_bench_input.py \
  --dataset-path datasets/graphrag_bench_medical \
  --output-dir generated/wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus__gpt-4o-mini \
  --index-model gpt-oss-20b
```

Проверьте непустую строку `with retrieved context: N/M`, иначе faithfulness и
retrieval metrics будут нулевыми. Дальше из отдельного чекаута
[GraphRAG-Benchmark](https://github.com/bond005/GraphRAG-Benchmark), в его
окружении:

```bash
export LLM_API_KEY="<ключ vsellm>"

python -m Evaluation.generation_eval --mode API \
  --model gemini-3-flash-preview --base_url https://api.vsellm.ru/v1 \
  --embedding_model text-embedding-3-small \
  --embedding_base_url https://api.vsellm.ru/v1 \
  --data_file <path>/graphrag_bench_input.json \
  --output_file <path>/generation_results.json --detailed_output

python -m Evaluation.retrieval_eval --mode API \
  --model gemini-3-flash-preview --base_url https://api.vsellm.ru/v1 \
  --data_file <path>/graphrag_bench_input.json \
  --output_file <path>/retrieval_results.json
```

| Тип вопроса | Метрики |
|---|---|
| Fact Retrieval | `rouge_score`, `answer_correctness` |
| Complex Reasoning | `rouge_score`, `answer_correctness` |
| Contextual Summarize | `answer_correctness`, `coverage_score` |
| Creative Generation | `answer_correctness`, `coverage_score`, `faithfulness` |

Retrieval eval даёт `context_relevancy` и `evidence_recall`; обе метрики читают
`context`, собранный из `<i>.context.json`.

### Итоговый отчёт и отказы

```bash
python natural_rag_evals/report_results.py \
  --output-dir generated/wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus__gpt-4o-mini \
  --dataset-path datasets/graphrag_bench_medical \
  --index-model gpt-oss-20b --hop-depth <N>

python engines/wikontic/local/report_refusals.py \
  --output-dir generated/wikontic_graphrag_bench_medical_gpt-oss-20b_dynamic_corpus__gpt-4o-mini \
  --dataset-path datasets/graphrag_bench_medical \
  --index-model gpt-oss-20b
```

Wikontic prompt предписывает вернуть `None`, если ответа в триплетах нет. Такой
отказ выглядит как обычный ответ и получает ноль по ROUGE/Coverage. Отдельный
отчёт различает «плохо отвечает» и «часто не отвечает».

### Старый протокол конвертации и судьи

```bash
ANSWERS_DIR=generated/<RUN_ID>__gpt-4o-mini/musique/gigachat-3.1-lightning/answers \
DATASET_NAME=musique \
  python natural_rag_evals/evaluation/convert_answers.py

DATASET_NAME=musique \
ANSWERS_DIR=generated/<RUN_ID>__gpt-4o-mini/musique/gigachat-3.1-lightning/answers \
JUDGE_MODEL_NAME=gemini-3-flash-preview \
  python natural_rag_evals/evaluation/jsonl_llm_judge_evaluate.py
```

## 8. Что оговорить в отчёте

Проверяйте равное покрытие корпуса перед сравнением качества. В одном сравнении
было:

```text
gpt-oss-20b           263/264   99.6%
Qwen2.5-7B-Instruct   256/264   97.0%
meno-lite-0.1         216/264   81.8%
```

Часть отставания meno объяснялась отсутствующими 18% документов, а не качеством
графа. Вопросы, чей источник не попал в индекс, обречены независимо от answer
model.

Дополнительные ограничения:

- У Wikontic зафиксирован `facebook/contriever`; контролируемая переменная между
  движками — LLM, не эмбеддер.
- Retrieval metrics можно сравнивать только при симметрично сохранённом контексте.
  RAGU сохраняет его при `--save-context`.
- В режиме `--qa-collapsing` Wikontic не возвращает опорные триплеты;
  `context_relevancy` и `evidence_recall` для такого прогона не считаются.
- Параллельная индексация, answer adapters, collection prefixes и resume —
  добавки этой обвязки, которых нет в апстриме; указывайте их в методике.
- `WIKONTIC_WORKERS=1` соответствует последовательному апстриму. Параллельный
  прогон измеряйте отдельно и сверяйте число триплетов: потокобезопасность
  aligner и inference DB не заявлена.

Локальные RAGU-эксперименты и decision model описаны отдельно в
[engines/ragu/local/README.md](../../ragu/local/README.md).
