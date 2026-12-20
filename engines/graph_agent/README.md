# Graph agent

Конфиг `graph_agent_lightrag_llms` использует готовые индексы `lightrag` и
`llms` для того же датасета. Агент получает `llms.txt` перед вопросом и
использует инструменты LightRAG для поиска вершин и рёбер, чтения вершин
и получения исходных чанков. Инструмент `lightrag_text_search` ищет
буквальные совпадения по графу и чанкам. Первый ход требует вызова инструмента,
на следующих ходах модель может продолжить поиск или ответить.

Запуск из корня репозитория после подготовки обоих индексов:

```bash
bash runs/runner/build.sh graph_agent
bash runs/all_experiments.sh graph_agent_lightrag_llms bl_medium
```
