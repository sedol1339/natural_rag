# Калибровка decision model через Brier

Команды запускаются из корня репозитория.
[Примеры запуска вариантов RAGU](../README.md#эксперименты-с-decision-model).

Вариант без рассуждения из OpenJev-RLCD (arXiv 2609.38850): первый токен
«да/нет» decision model дообучается Brier loss в виде LoRA-адаптера. Базовая
модель продолжает отвечать, адаптер только выбирает контекст.

1. Подготовьте JSONL с промптами и метками. Положительная метка соответствует
   чанку из gold-документа вопроса или извлечённым из такого чанка ребру
   или сущности. Скрипт читает поля `question`, `messages`, `label` и опциональное
   `p_yes` для сверки с кэшем vLLM.

2. Обучите адаптер. Нужны GPU, torch, `transformers<5`, `peft`.
   При наличии `p_yes` скрипт сверяет P(Y) с кэшем vLLM. Расхождение больше
   примерно 0.02 означает несовпадение промпта или шаблона.

   ```bash
   python engines/ragu/extensions/train_brier_readout.py \
     --model "/path/to/meno-lite-0.1" \
     --train decisions_train.jsonl \
     --train-ids 0-449 --val-ids 450-499 \
     --out adapters/meno-brier
   ```

3. Поднимите vLLM с `--enable-lora --max-lora-rank 16 --lora-modules
   meno-brier=<путь>`. Запустите ответы с `--decision-model-name meno-brier`
   и `--assistant-model-name meno-lite-0.1`. Порог выбирается на dev.

Обучение и проверка должны использовать разные вопросы, лучше разные датасеты.
Не пересэмплируйте позитивы: это ломает калибровку. Метки слабые — «из нужного
абзаца» не равно «нужно для ответа».
