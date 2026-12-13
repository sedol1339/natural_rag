# Локальные эксперименты RAGU

Команды запускаются из корня репозитория.

## OpenAI-совместимый эмбеддер на своей машине

Для готового индекса нужен совместимый эмбеддер. Для индекса MuSiQue из
примеров ниже поднимите gte-multilingual-base в отдельном окружении. Команды
используют пути Windows.

```bash
python -m venv .venv_embed
.venv_embed/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv_embed/Scripts/python -m pip install "sentence-transformers>=3,<6" "transformers>=4.40,<5"
.venv_embed/Scripts/python engines/ragu/local/serve_embedder.py --port 8002
```

Первый запуск скачивает около 600 МБ и код модели (`trust_remote_code`).
Для RTX 50xx используйте PyTorch из `whl/cu128`. Сверьте векторы с индексом.

```bash
.venv_embed/Scripts/python engines/ragu/local/check_embedder.py \
  --index-dir generated/ragu_musique/musique/gpt-oss-20b/index
```

Для `ragu_musique/gpt-oss-20b` (2026-10-16) косинус был 1.00000 по чанкам,
сущностям и отношениям. Раннеру передайте:

```text
--embed-base-url http://127.0.0.1:8002/v1
--embedding-model-name gte-multilingual-base
--embedding-dim 768
```

## Эксперименты с decision model

Замеры проводились на MuSiQue по индексу
`generated/ragu_musique/musique/gpt-oss-20b/index`. Нужны RAGU из ветки
`feature/decision-model` (установка в [../README.md](../README.md#installing-ragu)),
сервер эмбеддера и чекаут
[GraphRAG-Benchmark](https://github.com/bond005/GraphRAG-Benchmark) с отдельным
окружением.

Все варианты используют общий `--index-dir`, но пишут ответы в
`generated/ragu_musique__<variant>/` и имеют отдельный кэш.

```bash
: "${OPENAI_API_KEY:?Задайте ключ vsellm}"
export PYTHON="/path/to/ragu-env/bin/python"

engines/ragu/local/run_musique_variant.sh base 498

engines/ragu/local/run_musique_variant.sh dm_h2p30_na 498 \
  --always-answer --query-engine decision \
  --decision-model-name gpt-4o-mini \
  --select-hops 2 --select-pool-chunks 30
```

| Вариант | Дополнительные флаги |
|---|---|
| `base` | —, исходный LocalSearch |
| `base_na` | `--always-answer` |
| `base800` | `--context-budget 800` |
| `dm` | `--query-engine decision --decision-model-name gpt-4o-mini` |
| `dm_h2p30` | `dm` + `--select-hops 2 --select-pool-chunks 30` |
| `dm_h2p30_na` | `dm_h2p30` + `--always-answer` |
| `aug_h2` | `dm_h2p30` + `--select-keep-seed-context` |
| `*_r` | Тот же вариант + `--reason-first` |

Повторный запуск пропускает готовые ответы. Увеличение limit продолжает прогон.
`--force` канонического раннера перегенерирует ответы.

Варианты `cosine` (`--selector cosine`) и `ppr_dm`/`ppr_nodm`
(`--ppr-chunks 5`) относятся к старым флагам `LocalSearchEngine`. Для их
воспроизведения нужны коммит `14bbcd8` этого репозитория и `7662b7e` форка RAGU.

### Проверка переноса решений

`replay_decisions.py` повторяет решения Meno-Lite из
`itmo_results/calib.tar.gz` без запуска decision model и дословно сравнивает
контексты с прогоном `meno_t01`:

```bash
EMBED_BASE_URL=http://127.0.0.1:8002/v1 \
  python engines/ragu/local/replay_decisions.py --ids 0-19
```

### Судья GraphRAG-Benchmark

В эксперименте ответчик `gpt-4o-mini`, судья `gemini-3-flash-preview`.
Вопросы 0–99 использовались для настройки, 100–497 для проверки. Историческая
цена судьи составляла около 0.15 рубля за вопрос. Скрипт возобновляет оценку
по `eval_results*.json` и повторяет запросы, потерянные при сетевых сбоях.

```bash
: "${LLM_API_KEY:?Задайте ключ судьи}"
export GRAPHRAG_BENCH_ROOT="/path/to/GraphRAG-Benchmark"
export EVAL_PYTHON="/path/to/benchmark-env/bin/python"

bash engines/ragu/local/eval_graphrag_bench.sh dm_h2p30_na 100 497
PASS=pass2 bash engines/ragu/local/eval_graphrag_bench.sh dm_h2p30_na 100 497
```

`PASS=pass2` создаёт независимый набор `eval_results_pass2*.json`.
`compare_runs.py` усредняет проходы одного судьи. Для сравнения времени
запускайте варианты последовательно, каждый со своим LLM-кэшем.

### Офлайн-сравнение и диагностика

```bash
python engines/ragu/local/compare_runs.py \
  base base_na dm cosine base800 dm_h2p30 dm_h2p30_na --ids 100-497

python engines/ragu/local/gold_recall.py base dm_h2p30_na --ids 0-99

python engines/ragu/local/graph_reachability.py --ids 0-99
python engines/ragu/local/ppr_reachability.py --ids 0-99
```

`compare_runs.py` сравнивает каждый вариант с первым на общих вопросах: разница
AC, 95% парный bootstrap interval, p с поправкой Холма, улучшившиеся/ухудшившиеся
вопросы, этапное время и цена генерации. `gold_recall.py` считает долю
gold-документов в контексте.

`graph_reachability.py` показывает достижимость gold-чанков за 0–3 хопа и
кандидатов на каждом шаге. `ppr_reachability.py` проверяет, поднимает ли
Personalized PageRank gold-чанки выше косинуса. Для этой диагностики нужен
эмбеддер, но не LLM.

### Проверенный результат

На 395 отложенных вопросах MuSiQue:

| Вариант | AC | Разница с `base` | Контекст, токенов |
|---|---:|---:|---:|
| `base` | 38.3 | | 6253 |
| `base_na` | 42.4 | +4.1 [+2.3; +5.9] | 6253 |
| `dm` | 37.5 | −0.7 [−2.9; +1.4] | 753 |
| `cosine` | 30.7 | −7.6 [−10.3; −4.9] | 741 |
| `base800` | 32.1 | −6.1 [−8.3; −4.0] | 800 |
| `dm_h2p30` | 41.8 | +3.6 [+1.0; +6.2] | 964 |
| `dm_h2p30_na` | 46.0 | +7.8 [+5.0; +10.5] | 964 |
| HippoRAG 2 | 49.0 | +10.7 [+6.6; +14.8] | — |

`dm_h2p30_na` лучше `base_na` на 3.8 пункта [+1.3; +6.4]. Цена ответа: 7.9 с
против 2.2 с, 96 запросов decision model и около 0.41 рубля на генерацию против
0.087.

## Судья YandexGPT

[Как устроена обёртка YandexGPT](../../../natural_rag_evals/README.md#yandexgpt-как-судья).
Задайте `LLM_API_KEY` для Yandex Cloud и пути из предыдущего примера.

```bash
: "${LLM_API_KEY:?Задайте ключ Yandex Cloud}"
folder_id="your-folder-id"

PASS=yandex \
JUDGE_WRAPPER=natural_rag_evals/evaluation/judge_yandex.py \
JUDGE_CONCURRENCY=8 \
JUDGE_BASE_URL=https://llm.api.cloud.yandex.net/v1 \
JUDGE_MODEL="gpt://$folder_id/yandexgpt-5.1/latest" \
JUDGE_EMBEDDING_MODEL="emb://$folder_id/text-search-query/latest" \
  bash engines/ragu/local/eval_graphrag_bench.sh dm_h2p30_na 0 497

python engines/ragu/local/compare_runs.py \
  base base_na dm_h2p30_na --ids 100-497 --judge yandex
```

Оценки пишутся в `eval_results_yandex_*.json`; обычный проход их игнорирует.
На 398 отложенных вопросах MuSiQue выводы судей совпали по знаку и значимости
всех разниц (корреляция по вопросам 0.84–0.87), но YandexGPT давал примерно на
5 пунктов более высокий абсолютный уровень. Сравнивайте только варианты одного
судьи.

Для 2WikiMultiHopQA обёртке нужен явный
`DATASET_PATH=datasets/2wikimultihopqa/2wikimultihopqa.json`, а сравнению —
`--dataset 2wikimultihopqa --dataset-path ...`. Вариант на другом графе
записывается как `variant@index`, например `meno_base@MenoLite`.

## Калибровка decision model через Brier

Вариант без рассуждения из OpenJev-RLCD (arXiv 2609.38850): первый токен
«да/нет» decision model дообучается Brier loss в виде LoRA-адаптера. Базовая
модель продолжает отвечать, адаптер только выбирает контекст.

1. Соберите промпты из LLM-кэшей. Метка: чанк из gold-документа вопроса; ребро
   или сущность, извлечённые из такого чанка.

   ```bash
   python engines/ragu/local/harvest_decisions.py \
     --dataset-path datasets/2wikimultihopqa/2wikimultihopqa.json \
     --index-dir generated/ragu_2wikimultihopqa/2wikimultihopqa/gpt-oss-20b/index \
     --cache tmp/llm_cache_meno_dm \
     --cache tmp/llm_cache_meno_t01 \
     --out decisions_2wiki.jsonl
   ```

2. Посмотрите Brier, ECE, AUROC, AURC и Platt scaling на dev:

   ```bash
   python engines/ragu/local/calibration_report.py decisions_musique.jsonl \
     --dev 0-99 --test 100-497
   ```

3. Обучите адаптер. Нужны GPU, torch, `transformers<5`, `peft`. В начале скрипт
   сверяет P(Y) с кэшем vLLM; расхождение больше примерно 0.02 означает
   несовпадение промпта или шаблона.

   ```bash
   python engines/ragu/local/train_brier_readout.py \
     --model "/path/to/meno-lite-0.1" \
     --train decisions_2wiki.jsonl \
     --train-ids 0-449 --val-ids 450-499 \
     --out adapters/meno-brier
   ```

4. Поднимите vLLM с `--enable-lora --max-lora-rank 16 --lora-modules
   meno-brier=<путь>`, переоцените и сравните:

   ```bash
   python engines/ragu/local/rescore_decisions.py \
     --base-url http://127.0.0.1:8711/v1 --model meno-brier \
     --ids 100-497 decisions_musique.jsonl --out rescored_musique.jsonl

   python engines/ragu/local/calibration_report.py rescored_musique.jsonl \
     --score p_score --dev 0-99 --test 100-497
   ```

5. Запустите ответы с `--decision-model-name meno-brier`; отвечающая модель
   остаётся прежней (`ANSWER_MODEL=meno-lite-0.1`), порог выбирается на dev.

Обучение и проверка должны использовать разные вопросы, лучше разные датасеты.
Не пересэмплируйте позитивы: это ломает калибровку. Метки слабые — «из нужного
абзаца» не равно «нужно для ответа». На Meno-Lite адаптер, обученный на 2Wiki
0–449, поднял AUROC на MuSiQue с 0.71 до 0.90 и на BioASQ с 0.84 до 0.87, но
качество ответов выросло только на 2Wiki (+4.5 пункта).

## Прочие утилиты

| Скрипт | Назначение |
|---|---|
| [retrieval_funnel.py](retrieval_funnel.py) | Диагностика этапов retrieval |
| [refill_contexts.py](refill_contexts.py) | Дозаполнение сохранённых контекстов |
| [oracle_reader.py](oracle_reader.py) | Oracle-чтение по графу |
| [run_musique_variant.sh](run_musique_variant.sh) | Ответы одного варианта по общему индексу |
