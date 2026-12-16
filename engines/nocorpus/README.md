# Бейзлайн без корпуса

`nocorpus` отправляет в OpenRouter описание из `agent_description.txt` как
системное сообщение (если файл есть) и вопрос как сообщение пользователя.
Модель отвечает без документов и инструментов. Запрос не включает
`tools` и явно отключает [веб-плагин OpenRouter](https://openrouter.ai/docs/guides/features/plugins/overview).
Конфиг использует [GPT-6.2 Sol](https://openrouter.ai/openai/gpt-6.2-sol)
без суффикса `:online`.

Этап `index` сохраняет манифест с описанием агента и отпечатком корпуса для
штатной проверки в `infer`. Документы не сохраняются и не индексируются.
Ответ `index` возвращает `count: 0`.

Если OpenRouter завершил генерацию с `stop` или `length` и вернул пустой текст,
отчёт показывает такой ответ отдельно и присваивает ему 0 баллов при наличии
рубрики или эталона. Ошибки API по-прежнему прерывают инференс.

## Запуск

Выполните из корня репозитория на машине с доступом к OpenRouter. Нужны
Docker, окружение проекта и ключ в `OPENROUTER_KEY`. Для смоука на одном
вопросе выполните следующие команды.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag \
  -t natural-rag-nocorpus engines/nocorpus
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/nocorpus/configs/nocorpus_gpt_6_2_sol.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME"
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" \
  --answer-timeout 300 --limit-questions 1
stop_rest_api
```

Для полного прогона используйте блок `RUN_NOCORPUS` в
[runs/all_experiments.sh](../../runs/all_experiments.sh).
