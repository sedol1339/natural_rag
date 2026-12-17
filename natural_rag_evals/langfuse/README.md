# Просмотр HTTP-логов в Langfuse

Из корня репозитория запустите Docker и импортируйте сохранённый прогон одной командой.

```bash
natural_rag_evals/langfuse/start.sh generated/bl_tiny/ragu_gigachat_local
```

Скрипт принимает один или несколько каталогов прогонов либо отдельные
`requests_index` и `requests_infer`. При первом запуске Docker загрузит образы
Langfuse v4, PostgreSQL, ClickHouse, Redis и MinIO. Веб-интерфейс доступен на
[127.0.0.1:3000](http://127.0.0.1:3000). Чтобы выбрать другой порт, задайте
`NR_LANGFUSE_PORT` в окружении. Для входа используйте
`viewer@natural-rag.local` и пароль `NR_LANGFUSE_UI_PASSWORD` из файла
`natural_rag_evals/langfuse/.env`, который скрипт создаёт при первом запуске.

В проекте **Natural RAG Requests** откройте **Traces** и выберите запрос.
У чат-запросов вкладка **Messages** показывает роли, текст и вызовы инструментов.
Индексация и инференс находятся в отдельных сессиях. Каждый HTTP-запрос —
отдельный трейс с исходным временем, длительностью и токенами из ответа,
если API их вернул. Для старых прогонов расширьте временной диапазон в UI.

В каждой папке запросов скрипт переносит исходные `*.json.gz` в `raw/` без
изменения содержимого и пишет по одному OTLP JSON в `langfuse/`. Векторы
эмбеддингов доступны в сырых ответах. В Langfuse для них сохраняется число
векторов. Повторный запуск отправляет записи с теми же идентификаторами.

```bash
# Конвертация без Docker
natural_rag_evals/langfuse/start.sh --convert-only generated/bl_tiny/ragu_gigachat_local
# Остановить сервис и сохранить импортированные данные
natural_rag_evals/langfuse/start.sh --stop
```
