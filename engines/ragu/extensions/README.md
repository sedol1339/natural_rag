# Калибровка decision model через Brier

Команды запускаются из корня репозитория.
[Примеры запуска вариантов RAGU](../README.md#эксперименты-с-decision-model).

Вариант без рассуждения из OpenJev-RLCD (arXiv 2609.38850): первый токен
«да/нет» decision model дообучается Brier loss в виде LoRA-адаптера. Базовая
модель продолжает отвечать, адаптер только выбирает контекст.

1. Соберите промпты из LLM-кэшей. Метка: чанк из gold-документа вопроса; ребро
   или сущность, извлечённые из такого чанка.

   ```bash
   python engines/ragu/analysis/harvest_decisions.py \
     --dataset-path "datasets/$TRAIN_DATASET" \
     --index-dir "$TRAIN_INDEX_DIR" \
     --cache tmp/llm_cache_meno_dm \
     --cache tmp/llm_cache_meno_t01 \
     --out decisions_train.jsonl
   ```

2. Посмотрите Brier, ECE, AUROC, AURC и Platt scaling на dev:

   ```bash
   python engines/ragu/analysis/calibration_report.py decisions_test.jsonl \
     --dev 0-99 --test 100-497
   ```

3. Обучите адаптер. Нужны GPU, torch, `transformers<5`, `peft`. В начале скрипт
   сверяет P(Y) с кэшем vLLM; расхождение больше примерно 0.02 означает
   несовпадение промпта или шаблона.

   ```bash
   python engines/ragu/extensions/train_brier_readout.py \
     --model "/path/to/meno-lite-0.1" \
     --train decisions_train.jsonl \
     --train-ids 0-449 --val-ids 450-499 \
     --out adapters/meno-brier
   ```

4. Поднимите vLLM с `--enable-lora --max-lora-rank 16 --lora-modules
   meno-brier=<путь>`, переоцените и сравните:

   ```bash
   python engines/ragu/analysis/rescore_decisions.py \
     --base-url http://127.0.0.1:8711/v1 --model meno-brier \
     --ids 100-497 decisions_test.jsonl --out rescored_test.jsonl

   python engines/ragu/analysis/calibration_report.py rescored_test.jsonl \
     --score p_score --dev 0-99 --test 100-497
   ```

5. Запустите ответы с `--decision-model-name meno-brier`; отвечающая модель
   остаётся прежней (`--assistant-model-name meno-lite-0.1`), порог выбирается на dev.

Обучение и проверка должны использовать разные вопросы, лучше разные датасеты.
Не пересэмплируйте позитивы: это ломает калибровку. Метки слабые — «из нужного
абзаца» не равно «нужно для ответа».
