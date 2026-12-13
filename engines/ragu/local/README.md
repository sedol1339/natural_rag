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
`feature/decision-model` (установка в [../README.md](../README.md#installing-ragu))
и сервер эмбеддера.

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

### Оценка и диагностика

```bash
python -m natural_rag_evals evaluate \
  --dataset-path datasets/musique --output-dir generated/ragu_musique__dm_h2p30_na \
  --index-model gpt-oss-20b

python engines/ragu/local/gold_recall.py base dm_h2p30_na --ids 0-99

python engines/ragu/local/graph_reachability.py --ids 0-99
python engines/ragu/local/ppr_reachability.py --ids 0-99
```

`gold_recall.py` считает долю gold-документов в контексте.

`graph_reachability.py` показывает достижимость gold-чанков за 0–3 хопа и
кандидатов на каждом шаге. `ppr_reachability.py` проверяет, поднимает ли
Personalized PageRank gold-чанки выше косинуса. Для этой диагностики нужен
эмбеддер, но не LLM.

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
