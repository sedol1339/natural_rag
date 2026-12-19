# Диагностика сохранённого индекса RAGU

## Визуализация графа эксперимента

`render_graph.py` читает `index/storage/knowledge_graph.gml` и строит SVG
с силовой укладкой Graphviz (`sfdp`). Размер узла зависит от числа соседей.
Подписи видны у самых связных узлов. Названия всех сущностей и типы отношений
доступны при наведении. Параллельные отношения между одной парой узлов
объединяются в одну стрелку с перечислением типов отношений. `--labels`
управляет числом подписей.

Для запуска нужны NetworkX (входит в зависимости окружения RAGU) и Graphviz.
Команды выполняются из корня репозитория.

```bash
sudo apt-get install graphviz
engines/ragu/.venv/bin/python engines/ragu/analysis/render_graph.py \
  --index-dir generated/bl_medium/ragu_local_30k/index
```

Результат по умолчанию сохраняется в `graph.svg` рядом с `index/`.
Другой путь можно задать через `--output`.
